#!/usr/bin/env python3
import os
import sys
import math
import time
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import argparse
import csv

# Ensure local modules are importable when executed from anywhere
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.append(THIS_DIR)

try:
    from hilbert_phase import compute_phase_hilbert
except Exception:
    # Fallback to explicit path import
    import importlib.util
    hp_path = os.path.join(THIS_DIR, 'hilbert_phase.py')
    spec = importlib.util.spec_from_file_location('hilbert_phase', hp_path)
    hp = importlib.util.module_from_spec(spec)  # type: ignore
    assert spec and spec.loader, f"Cannot load module spec for {hp_path}"
    spec.loader.exec_module(hp)  # type: ignore
    compute_phase_hilbert = hp.compute_phase_hilbert  # type: ignore

try:
    from simple_pfnn import PFNN
except Exception:
    import importlib.util
    sp_path = os.path.join(THIS_DIR, 'simple_pfnn.py')
    spec2 = importlib.util.spec_from_file_location('simple_pfnn', sp_path)
    sp = importlib.util.module_from_spec(spec2)  # type: ignore
    assert spec2 and spec2.loader, f"Cannot load module spec for {sp_path}"
    spec2.loader.exec_module(sp)  # type: ignore
    PFNN = sp.PFNN  # type: ignore


def build_features(angles: torch.Tensor, n_harmonics: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    angles: (T,3) tensor [stroke, deviation, rotation]
    returns features (T, D) and phase (T,)
    Features include: angles (3), d/dt angles (3), sin(2πϕ), cos(2πϕ), and phase as last column.
    """
    a = angles
    da = torch.zeros_like(a)
    da[1:] = a[1:] - a[:-1]
    # Hilbert phase from stroke (col 0)
    phase = torch.from_numpy(compute_phase_hilbert(a[:, 0].cpu().numpy())).to(a.dtype)
    # fundamental sin/cos
    sin_list = [torch.sin(2 * math.pi * phase).unsqueeze(-1)]
    cos_list = [torch.cos(2 * math.pi * phase).unsqueeze(-1)]
    # higher harmonics (2ϕ..nϕ)
    for n in range(2, max(1, n_harmonics) + 1):
        sin_list.append(torch.sin(2 * math.pi * n * phase).unsqueeze(-1))
        cos_list.append(torch.cos(2 * math.pi * n * phase).unsqueeze(-1))
    sincos = torch.cat(sin_list + cos_list, dim=-1)
    feats_no_phase = torch.cat([a, da, sincos], dim=-1)
    feats = torch.cat([feats_no_phase, phase.unsqueeze(-1)], dim=-1)
    return feats, phase


def zscore_fit(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mu = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True) + 1e-8
    return mu, std


def zscore_apply(x: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mu) / std


def main():
    parser = argparse.ArgumentParser(description='Train PFNN on PRSSM with optional target lead (lag compensation).')
    parser.add_argument('--lead', type=int, default=0, help='Target lead k (frames). X[t] -> Y[t+k]. Default 0.')
    parser.add_argument('--epochs', type=int, default=30, help='Training epochs for a single run (default: 30).')
    parser.add_argument('--harmonics', type=int, default=1, help='Number of phase harmonics to include (1=fundamental only).')
    parser.add_argument('--nslices', type=int, default=6, help='PFNN nslices (default: 6).')
    parser.add_argument('--hidden', type=int, default=32, help='PFNN hidden width (default: 32).')
    # Scan options
    parser.add_argument('--scan-leads', action='store_true', help='Scan a list of lead values and compare on validation set.')
    parser.add_argument('--leads', type=str, default='0,1,2,3,4,5', help='Comma-separated lead list for scanning (default: 0-5).')
    parser.add_argument('--scan-epochs', type=int, default=12, help='Epochs per lead during scan (default: 12).')
    parser.add_argument('--select', type=str, default='mae_mean', choices=['mae_mean', 'r2_mean'], help='Selection metric for scan (min mae_mean or max r2_mean).')
    args = parser.parse_args()
    lead = max(0, int(args.lead))
    repo_root = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.join(os.path.dirname(repo_root), 'AdaptiveSpectrumLayer', 'ML', 'Data')
    kin_pt = os.path.join(data_root, 'kinematics_prssm.pt')
    forc_pt = os.path.join(data_root, 'forces_prssm.pt')
    kinematics = torch.load(kin_pt)  # (N,T,3)
    forces = torch.load(forc_pt)      # (N,T,5)
    assert isinstance(kinematics, torch.Tensor) and kinematics.ndim == 3
    assert isinstance(forces, torch.Tensor) and forces.ndim == 3

    N, T, _ = kinematics.shape
    # Split by sequences: 80/10/10
    n_train = int(0.8 * N)
    n_val = int(0.1 * N)
    idx_train = slice(0, n_train)
    idx_val = slice(n_train, n_train + n_val)
    idx_test = slice(n_train + n_val, N)

    def train_with_lead(lead_val: int, epochs: int) -> dict:
        # Build sets with lead
        def build_set(kin_set: torch.Tensor, forc_set: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            feat_list, targ_list = [], []
            for i in range(kin_set.shape[0]):
                feats_i, _ = build_features(kin_set[i])
                targ_i = forc_set[i]
                if lead_val > 0:
                    T_i = min(feats_i.shape[0], targ_i.shape[0])
                    if T_i - lead_val <= 0:
                        continue
                    feats_i = feats_i[:T_i - lead_val]
                    targ_i = targ_i[lead_val:T_i]
                feat_list.append(feats_i)
                targ_list.append(targ_i)
            X = torch.cat(feat_list, dim=0)
            Y = torch.cat(targ_list, dim=0)
            return X, Y

        X_train, Y_train = build_set(kinematics[idx_train], forces[idx_train])
        X_val, Y_val = build_set(kinematics[idx_val], forces[idx_val])
        X_test, Y_test = build_set(kinematics[idx_test], forces[idx_test])

        mu_x, std_x = zscore_fit(X_train[:, :-1])
        mu_y, std_y = zscore_fit(Y_train)
        def normX(x):
            return torch.cat([zscore_apply(x[:, :-1], mu_x, std_x), x[:, -1:].clone()], dim=-1)
        X_train_n, X_val_n, X_test_n = normX(X_train), normX(X_val), normX(X_test)
        Y_train_n, Y_val_n, Y_test_n = zscore_apply(Y_train, mu_y, std_y), zscore_apply(Y_val, mu_y, std_y), zscore_apply(Y_test, mu_y, std_y)

        batch_size = 256
        train_loader = DataLoader(TensorDataset(X_train_n, Y_train_n), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val_n, Y_val_n), batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(TensorDataset(X_test_n, Y_test_n), batch_size=batch_size, shuffle=False)

        model = PFNN(input_dim=X_train_n.shape[1], output_dim=Y_train_n.shape[1], nslices=args.nslices, hidden=args.hidden)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.L1Loss()

        start_ts = int(time.time())
        start_str = time.strftime('%Y%m%d-%H%M%S')
        run_dir = os.path.join(repo_root, 'runs', f'pfnn_prssm_{start_str}_{start_ts}_lead{lead_val}_harm{args.harmonics}_ns{args.nslices}_h{args.hidden}')
        writer = SummaryWriter(run_dir)

        def evaluate(loader):
            model.eval()
            total = 0
            loss_sum = 0.0
            with torch.no_grad():
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    pred = model(xb)
                    loss = loss_fn(pred, yb)
                    loss_sum += loss.item() * xb.size(0)
                    total += xb.size(0)
            return loss_sum / max(1, total)

        def eval_physical_metrics(loader):
            """Evaluate per-channel MAE and R^2 in physical space (after inverse normalization)."""
            model.eval()
            C = Y_train.shape[1]
            abs_sum = torch.zeros(C)
            ss_res = torch.zeros(C)
            sum_y = torch.zeros(C)
            sum_y2 = torch.zeros(C)
            count = 0
            with torch.no_grad():
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    pred_n = model(xb)
                    # inverse transform to physical space
                    pred = pred_n.cpu() * std_y + mu_y
                    true = yb.cpu() * std_y + mu_y
                    err = pred - true
                    abs_sum += err.abs().sum(0)
                    ss_res += (err ** 2).sum(0)
                    sum_y += true.sum(0)
                    sum_y2 += (true ** 2).sum(0)
                    count += true.shape[0]
            mae = abs_sum / max(1, count)
            mean_y = sum_y / max(1, count)
            ss_tot = sum_y2 - count * (mean_y ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-12)
            return mae, r2

        def log_val_sequence_plots(epoch: int, seq_idx: int | None = None, every: int = 5) -> None:
            """Log per-channel true vs pred plots on a representative validation sequence to TensorBoard.
            Saves PNGs under run_dir as well. Runs every `every` epochs (including epoch 0).
            """
            if epoch % every != 0:
                return
            try:
                import matplotlib.pyplot as plt
            except Exception:
                return  # plotting optional; skip if matplotlib missing

            # choose first val sequence by default
            seq_idx = seq_idx if seq_idx is not None else n_train
            feats, _ = build_features(kinematics[seq_idx])
            Xn = torch.cat([(feats[:, :-1] - mu_x) / std_x, feats[:, -1:].clone()], dim=-1)
            # align with lead for plotting
            if lead_val > 0:
                T0 = min(Xn.shape[0], forces[seq_idx].shape[0])
                Xn = Xn[:T0 - lead_val]
                true_seq = forces[seq_idx][lead_val:T0]
            else:
                true_seq = forces[seq_idx]
            with torch.no_grad():
                pred_n = model(Xn.to(device)).cpu()
            pred = pred_n * std_y + mu_y
            true = true_seq
            ch_labels = ['Fx','Fy','Mx','My','Mz'] if true.shape[1] == 5 else [f'ch{i}' for i in range(true.shape[1])]

            plots_dir = os.path.join(run_dir, f'epoch_plots_seq{seq_idx}')
            os.makedirs(plots_dir, exist_ok=True)
            t = range(true.shape[0])
            for i, lab in enumerate(ch_labels):
                fig = None
                try:
                    fig = plt.figure(figsize=(8, 3))
                    plt.plot(t, true[:, i].numpy(), label=f'True {lab}', linewidth=1.0)
                    plt.plot(t, pred[:, i].numpy(), label=f'Pred {lab}', linewidth=1.0)
                    plt.title(f'Val seq #{seq_idx}: {lab} (epoch {epoch})')
                    plt.xlabel('Sample'); plt.ylabel('Value'); plt.legend(loc='best'); plt.tight_layout()
                    # TB
                    writer.add_figure(f'Val/Plots/{lab}', fig, global_step=epoch)
                    # PNG
                    out_png = os.path.join(plots_dir, f'epoch{epoch:03d}_{lab}.png')
                    fig.savefig(out_png, dpi=150)
                finally:
                    if fig is not None:
                        plt.close(fig)

        epochs_local = args.epochs if not args.scan_leads else epochs
        best_val = float('inf')
        for ep in range(epochs_local):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                pred = model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
            val_loss = evaluate(val_loader)
            train_loss = evaluate(train_loader)
            writer.add_scalar('Loss/Train', train_loss, ep)
            writer.add_scalar('Loss/Val', val_loss, ep)
            # Log physical-space per-channel metrics on validation set
            mae_val, r2_val = eval_physical_metrics(val_loader)
            ch_labels = ['Fx','Fy','Mx','My','Mz'] if mae_val.numel() == 5 else [f'ch{i}'] * mae_val.numel()
            for i in range(mae_val.numel()):
                name = ch_labels[i] if i < len(ch_labels) else f'ch{i}'
                writer.add_scalar(f'Val/MAE_physical/{name}', mae_val[i].item(), ep)
                writer.add_scalar(f'Val/R2_physical/{name}', r2_val[i].item(), ep)
            if val_loss < best_val:
                best_val = val_loss
                torch.save({'model': model.state_dict(), 'mu_x': mu_x, 'std_x': std_x, 'mu_y': mu_y, 'std_y': std_y}, os.path.join(run_dir, 'best.pt'))
            print(f"[Epoch {ep}] Train {train_loss:.4f} | Val {val_loss:.4f}")
            log_val_sequence_plots(ep, seq_idx=n_train, every=5)

        # Final val metrics
        mae_val_final, r2_val_final = eval_physical_metrics(val_loader)

        # Test (on best)
        ckpt = torch.load(os.path.join(run_dir, 'best.pt'), map_location=device)
        model.load_state_dict(ckpt['model'])
        test_loss = evaluate(test_loader)
        mae_test, r2_test = eval_physical_metrics(test_loader)
        ch_labels = ['Fx','Fy','Mx','My','Mz'] if mae_test.numel() == 5 else [f'ch{i}'] * mae_test.numel()
        for i in range(mae_test.numel()):
            name = ch_labels[i] if i < len(ch_labels) else f'ch{i}'
            writer.add_scalar(f'Test/MAE_physical/{name}', mae_test[i].item(), 0)
            writer.add_scalar(f'Test/R2_physical/{name}', r2_test[i].item(), 0)
        writer.add_hparams(
            {'model': 'PFNN', 'nslices': args.nslices, 'hidden': args.hidden, 'harmonics': args.harmonics, 'lead': lead_val, 'epochs': epochs_local},
            {'hparam/test_mae_zscore': test_loss,
             **{f'hparam/test_MAE_phys_{ch_labels[i] if i < len(ch_labels) else f"ch{i}"}': mae_test[i].item() for i in range(mae_test.numel())}}
        )
        print(f"[Test] MAE (zscore space): {test_loss:.4f}")
        print(f"[Test] MAE physical per channel: {mae_test.tolist()}")
        print(f"[Test] R2  physical per channel: {r2_test.tolist()}")

        # Plot first test sequence (already aligned above for lead)
        try:
            import matplotlib.pyplot as plt
            idx0 = n_train + n_val
            feats0, _ = build_features(kinematics[idx0])
            Xn0 = torch.cat([(feats0[:, :-1] - mu_x) / std_x, feats0[:, -1:].clone()], dim=-1)
            if lead_val > 0:
                T0 = min(Xn0.shape[0], forces[idx0].shape[0])
                Xn0 = Xn0[:T0 - lead_val]
            with torch.no_grad():
                Yn0_pred_n = model(Xn0.to(device)).cpu()
            Yn0_pred = Yn0_pred_n * std_y + mu_y
            Y0_true = forces[idx0][lead_val:lead_val + Yn0_pred.shape[0]] if lead_val > 0 else forces[idx0]
            ch_labels = ['Fx','Fy','Mx','My','Mz'] if Y0_true.shape[1] == 5 else [f'ch{i}' for i in range(Y0_true.shape[1])]
            plots_dir = os.path.join(run_dir, f'plots_seq{idx0}')
            os.makedirs(plots_dir, exist_ok=True)
            t = range(Y0_true.shape[0])
            for i in range(Y0_true.shape[1]):
                fig = plt.figure(figsize=(10, 4))
                plt.plot(t, Y0_true[:, i].numpy(), label=f'True {ch_labels[i]}', linewidth=1.2)
                plt.plot(t, Yn0_pred[:, i].numpy(), label=f'Pred {ch_labels[i]}', linewidth=1.2)
                plt.xlabel('Sample'); plt.ylabel('Value'); plt.title(f'Test seq #{idx0}: {ch_labels[i]} (true vs pred)')
                plt.legend(loc='best'); plt.tight_layout()
                out_png = os.path.join(plots_dir, f'{ch_labels[i]}_true_vs_pred.png')
                fig.savefig(out_png, dpi=150); plt.close(fig)
        except Exception as e:
            print(f"[WARN] Could not generate plots automatically: {e}")

        # Return summary
        return {
            'lead': lead_val,
            'run_dir': run_dir,
            'val_mae_mean': float(mae_val_final.mean().item()),
            'val_r2_mean': float(r2_val_final.mean().item()),
            'test_mae_mean': float(mae_test.mean().item()),
            'test_r2_mean': float(r2_test.mean().item()),
        }

    # =========================
    # Single run or scanning
    # =========================
    if args.scan_leads:
        # Parse leads list
        candidates = [int(x.strip()) for x in args.leads.split(',') if x.strip() != '']
        results = []
        for k in candidates:
            print(f"===== Scanning lead={k} (epochs={args.scan_epochs}) =====")
            res = train_with_lead(k, epochs=args.scan_epochs)
            results.append(res)
        # Save summary CSV
        summary_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs', f'scan_summary_{int(time.time())}.csv')
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
        with open(summary_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['lead','run_dir','val_mae_mean','val_r2_mean','test_mae_mean','test_r2_mean'])
            w.writeheader(); w.writerows(results)
        print(f"Scan summary saved to: {summary_path}")
        # Select best
        if args.select == 'mae_mean':
            best = min(results, key=lambda d: d['val_mae_mean'])
        else:
            best = max(results, key=lambda d: d['val_r2_mean'])
        print(f"Best lead by {args.select}: {best['lead']} (val_mae_mean={best['val_mae_mean']:.4f}, val_r2_mean={best['val_r2_mean']:.4f})")
        # Optionally run full epochs with best lead if epochs > scan_epochs
        if args.epochs > args.scan_epochs:
            print(f"Running full training with best lead={best['lead']} for epochs={args.epochs}")
            train_with_lead(best['lead'], epochs=args.epochs)
    else:
        train_with_lead(lead, epochs=args.epochs)

    # === Plotting: per-channel prediction vs true on a representative test sequence ===
    try:
        import matplotlib.pyplot as plt
        # choose first test sequence
        idx0 = n_train + n_val
        feats0, _ = build_features(kinematics[idx0])
        Xn0 = torch.cat([(feats0[:, :-1] - mu_x) / std_x, feats0[:, -1:].clone()], dim=-1)
        if lead > 0:
            T0 = min(Xn0.shape[0], forces[idx0].shape[0])
            Xn0 = Xn0[:T0 - lead]
        with torch.no_grad():
            Yn0_pred_n = model(Xn0.to(device)).cpu()
        Yn0_pred = Yn0_pred_n * std_y + mu_y
        Y0_true = forces[idx0][lead:lead + Yn0_pred.shape[0]] if lead > 0 else forces[idx0]
        ch_labels = ['Fx','Fy','Mx','My','Mz'] if Y0_true.shape[1] == 5 else [f'ch{i}' for i in range(Y0_true.shape[1])]
        plots_dir = os.path.join(run_dir, f'plots_seq{idx0}')
        os.makedirs(plots_dir, exist_ok=True)
        t = range(Y0_true.shape[0])
        for i in range(Y0_true.shape[1]):
            plt.figure(figsize=(10, 4))
            plt.plot(t, Y0_true[:, i].numpy(), label=f'True {ch_labels[i]}', linewidth=1.2)
            plt.plot(t, Yn0_pred[:, i].numpy(), label=f'Pred {ch_labels[i]}', linewidth=1.2)
            plt.xlabel('Sample')
            plt.ylabel('Value')
            plt.title(f'Test seq #{idx0}: {ch_labels[i]} (true vs pred)')
            plt.legend(loc='best')
            plt.tight_layout()
            out_png = os.path.join(plots_dir, f'{ch_labels[i]}_true_vs_pred.png')
            plt.savefig(out_png, dpi=150)
            plt.close()
        print(f"Saved per-channel plots to: {plots_dir}")
    except Exception as e:
        print(f"[WARN] Could not generate plots automatically: {e}")

    writer.close()


if __name__ == '__main__':
    main()
