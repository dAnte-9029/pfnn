#!/usr/bin/env python3
"""
Train PFNN on the ASL 'ours' dataset (forward mapping: kinematics -> forces).

Data paths (reused from AdaptiveSpectrumLayer):
  - AdaptiveSpectrumLayer/ML/Data/kinematics_clean.pt  (list of [T_i,3])
  - AdaptiveSpectrumLayer/ML/Data/forces_clean.pt      (list of [T_i,4])

This script supports variable-length sequences by concatenating all time steps
across sequences into a single flat dataset.
"""

import os
import sys
import time
import math
import argparse
from typing import Tuple, List

import numpy as np
from scipy import signal as sig
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

# Ensure local imports
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.append(THIS_DIR)

try:
    from hilbert_phase import compute_phase_hilbert
except Exception:
    import importlib.util
    hp_path = os.path.join(THIS_DIR, 'hilbert_phase.py')
    spec = importlib.util.spec_from_file_location('hilbert_phase', hp_path)
    hp = importlib.util.module_from_spec(spec)  # type: ignore
    assert spec and spec.loader
    spec.loader.exec_module(hp)  # type: ignore
    compute_phase_hilbert = hp.compute_phase_hilbert  # type: ignore

try:
    from simple_pfnn import PFNN
except Exception:
    import importlib.util
    sp_path = os.path.join(THIS_DIR, 'simple_pfnn.py')
    spec2 = importlib.util.spec_from_file_location('simple_pfnn', sp_path)
    sp = importlib.util.module_from_spec(spec2)  # type: ignore
    assert spec2 and spec2.loader
    spec2.loader.exec_module(sp)  # type: ignore
    PFNN = sp.PFNN  # type: ignore


def _hilbert_phase_bandpass(x: np.ndarray, fs: float, bw_ratio: float = 0.5, order: int = 3) -> np.ndarray:
    """Band‑pass around f0 then Hilbert to get phase in [0,1).
    - Estimate main frequency f0 via periodogram (skip DC)
    - Butterworth bandpass [f0*(1-bw_ratio), f0*(1+bw_ratio)]
    - Return (unwrap(angle(hilbert(x_f))) mod 2π) / 2π
    """
    x = np.asarray(x, dtype=float)
    x = x - np.median(x)
    f, Pxx = sig.periodogram(x, fs)
    if len(f) > 1:
        f0 = f[1:][np.argmax(Pxx[1:])]
    else:
        f0 = fs / 10.0
    lo = max(0.05, f0 * (1 - bw_ratio))
    hi = min(0.99 * fs / 2, f0 * (1 + bw_ratio))
    if not (lo < hi):
        lo = max(0.05, f0 * 0.5)
        hi = min(0.99 * fs / 2, f0 * 1.5)
    try:
        b, a = sig.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype='band')
        x_f = sig.filtfilt(b, a, x)
    except Exception:
        x_f = x
    analytic = sig.hilbert(x_f)
    phi = np.unwrap(np.angle(analytic))
    phase = (np.mod(phi, 2 * np.pi)) / (2 * np.pi)
    return phase


def build_features(
    angles: torch.Tensor,
    n_harmonics: int = 1,
    phase_method: str = 'bandpass',
    fs: float = 5000.0,
    bw_ratio: float = 0.5,
    bp_order: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """angles: (T,3) -> features: (T,D), phase: (T,)
    Features: angles (3), d/dt(3), sin/cos(k*phase), k=1..n.
    phase_method: 'bandpass' (band-pass + Hilbert) or 'hilbert' (raw Hilbert).
    """
    a = angles
    da = torch.zeros_like(a)
    da[1:] = a[1:] - a[:-1]
    if phase_method.lower() == 'bandpass':
        phase_np = _hilbert_phase_bandpass(a[:, 0].cpu().numpy(), fs=fs, bw_ratio=bw_ratio, order=bp_order)
    else:
        phase_np = compute_phase_hilbert(a[:, 0].cpu().numpy())
    phase = torch.from_numpy(phase_np).to(a.dtype)
    sin_list = [torch.sin(2*math.pi*phase).unsqueeze(-1)]
    cos_list = [torch.cos(2*math.pi*phase).unsqueeze(-1)]
    for n in range(2, max(1, n_harmonics) + 1):
        sin_list.append(torch.sin(2*math.pi*n*phase).unsqueeze(-1))
        cos_list.append(torch.cos(2*math.pi*n*phase).unsqueeze(-1))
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
    parser = argparse.ArgumentParser(description='Train PFNN (ours dataset) for forward mapping: kinematics->forces')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lead', type=int, default=0, help='Target lead k (frames) per-sequence; X[t] -> Y[t+k]')
    parser.add_argument('--harmonics', type=int, default=1)
    parser.add_argument('--nslices', type=int, default=6)
    parser.add_argument('--hidden', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--phase-method', type=str, default='bandpass', choices=['bandpass','hilbert'], help='Phase extraction method.')
    parser.add_argument('--fs', type=float, default=5000.0, help='Sampling rate (Hz) for band-pass Hilbert.')
    parser.add_argument('--bw-ratio', type=float, default=0.5, help='Band width ratio around f0 for band-pass (e.g., 0.5 => f0±50%).')
    parser.add_argument('--bp-order', type=int, default=3, help='Butterworth band-pass order.')
    parser.add_argument('--analyze-cycles', action='store_true', help='Analyze cycle metrics (period variance / spectral entropy / PLV) and save CSV before training.')
    args = parser.parse_args()

    repo_root = os.path.dirname(THIS_DIR)
    data_root = os.path.join(repo_root, 'AdaptiveSpectrumLayer', 'ML', 'Data')
    kin_path = os.path.join(data_root, 'kinematics_clean.pt')
    forc_path = os.path.join(data_root, 'forces_clean.pt')
    kinematics: List[torch.Tensor] = torch.load(kin_path)  # list of [T_i,3]
    forces: List[torch.Tensor] = torch.load(forc_path)      # list of [T_i,4]
    assert isinstance(kinematics, list) and isinstance(forces, list)
    assert len(kinematics) == len(forces)

    # Split by experiments 75/10/15 as in ASL
    N = len(kinematics)
    n_train = int(0.75 * N)
    n_val = int(0.10 * N)
    idx_train = slice(0, n_train)
    idx_val = slice(n_train, n_train + n_val)
    idx_test = slice(n_train + n_val, N)

    def build_set(kin_list: List[torch.Tensor], forc_list: List[torch.Tensor]):
        feat_list, targ_list = [], []
        for a, y in zip(kin_list, forc_list):
            feats_i, _ = build_features(
                a,
                n_harmonics=args.harmonics,
                phase_method=args.phase_method,
                fs=args.fs,
                bw_ratio=args.bw_ratio,
                bp_order=args.bp_order,
            )
            T_i = min(feats_i.shape[0], y.shape[0])
            if args.lead > 0:
                if T_i - args.lead <= 0:
                    continue
                feats_i = feats_i[:T_i - args.lead]
                y_i = y[args.lead:T_i]
            else:
                feats_i = feats_i[:T_i]
                y_i = y[:T_i]
            feat_list.append(feats_i)
            targ_list.append(y_i)
        X = torch.cat(feat_list, dim=0)
        Y = torch.cat(targ_list, dim=0)
        return X, Y

    X_train, Y_train = build_set(kinematics[idx_train], forces[idx_train])
    X_val, Y_val = build_set(kinematics[idx_val], forces[idx_val])
    X_test, Y_test = build_set(kinematics[idx_test], forces[idx_test])

    # =========================
    # Optional: cycle analysis (stroke-based)
    # =========================
    if args.analyze-cycles:
        import csv
        def spectral_entropy(x: np.ndarray, fs: float) -> float:
            f, Pxx = sig.periodogram(x - np.median(x), fs)
            P = Pxx + 1e-12
            P = P / P.sum()
            H = -np.sum(P * np.log(P)) / np.log(len(P))
            return float(H)

        def cycles_and_plv(stroke: np.ndarray, y: np.ndarray, fs: float) -> tuple:
            # detect peaks on smoothed stroke
            x = stroke - np.median(stroke)
            f, Pxx = sig.periodogram(x, fs)
            f0 = f[1:][np.argmax(Pxx[1:])] if len(f) > 1 else fs/10
            dmin = max(1, int(fs / max(f0, 1e-3) * 0.6))
            peaks, _ = sig.find_peaks(sig.savgol_filter(x, 11, 2) if len(x)>=11 else x, distance=dmin)
            periods = np.diff(peaks) / fs if len(peaks) > 1 else np.array([])
            per_mean = float(periods.mean()) if periods.size else float('nan')
            per_std  = float(periods.std()) if periods.size else float('nan')
            per_cv   = float(periods.std()/ (periods.mean()+1e-12)) if periods.size else float('nan')
            # PLV between stroke phase and y phase around f0
            ph_st = _hilbert_phase_bandpass(stroke, fs, bw_ratio=args.bw_ratio, order=args.bp_order)
            ph_y  = _hilbert_phase_bandpass(y,      fs, bw_ratio=args.bw_ratio, order=args.bp_order)
            dphi = ph_y - ph_st
            plv = np.abs(np.mean(np.exp(1j * 2*np.pi * dphi)))
            return f0, per_mean, per_std, per_cv, float(plv)

        # Prepare CSV
        run_tmp_dir = os.path.join(THIS_DIR, 'runs', f'analysis_{int(time.time())}')
        os.makedirs(run_tmp_dir, exist_ok=True)
        csv_path = os.path.join(run_tmp_dir, 'cycle_analysis.csv')
        with open(csv_path, 'w', newline='') as fcsv:
            writer = csv.writer(fcsv)
            writer.writerow(['split','seq_idx','f0_hz','period_mean_s','period_std_s','period_cv','spec_entropy','plv_F1','plv_F2','plv_F3','plv_F4'])
            # analyze per sequence for all splits
            for split_name, kin_list, forc_list, base_idx in [
                ('train', kinematics[idx_train], forces[idx_train], 0),
                ('val',   kinematics[idx_val],   forces[idx_val],   n_train),
                ('test',  kinematics[idx_test],  forces[idx_test],  n_train + n_val)
            ]:
                for s_idx, (a, y) in enumerate(zip(kin_list, forc_list)):
                    stroke = a[:, 0].numpy()
                    se = spectral_entropy(stroke, fs=args.fs)
                    # PLV per force channel
                    plvs = []
                    f0, pm, ps, pcv, _ = cycles_and_plv(stroke, y[:, 0].numpy(), fs=args.fs)
                    plvs.append(cycles_and_plv(stroke, y[:, 0].numpy(), fs=args.fs)[-1])
                    for ch in range(1, y.shape[1]):
                        plvs.append(cycles_and_plv(stroke, y[:, ch].numpy(), fs=args.fs)[-1])
                    writer.writerow([split_name, base_idx + s_idx, f0, pm, ps, pcv, se] + plvs)
        print(f"[Analysis] Cycle metrics saved to: {csv_path}")

    # Normalize features (excluding last col=phase) and targets via train stats
    mu_x, std_x = zscore_fit(X_train[:, :-1])
    mu_y, std_y = zscore_fit(Y_train)
    def normX(x):
        return torch.cat([zscore_apply(x[:, :-1], mu_x, std_x), x[:, -1:].clone()], dim=-1)
    X_train_n, X_val_n, X_test_n = normX(X_train), normX(X_val), normX(X_test)
    Y_train_n, Y_val_n, Y_test_n = zscore_apply(Y_train, mu_y, std_y), zscore_apply(Y_val, mu_y, std_y), zscore_apply(Y_test, mu_y, std_y)

    train_loader = DataLoader(TensorDataset(X_train_n, Y_train_n), batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(TensorDataset(X_val_n,   Y_val_n),   batch_size=args.batch_size, shuffle=False)
    test_loader  = DataLoader(TensorDataset(X_test_n,  Y_test_n),  batch_size=args.batch_size, shuffle=False)

    model = PFNN(input_dim=X_train_n.shape[1], output_dim=Y_train_n.shape[1], nslices=args.nslices, hidden=args.hidden)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.L1Loss()

    start_ts = int(time.time())
    start_str = time.strftime('%Y%m%d-%H%M%S')
    run_dir = os.path.join(THIS_DIR, 'runs', f'pfnn_ours_{start_str}_{start_ts}_lead{args.lead}_harm{args.harmonics}_ns{args.nslices}_h{args.hidden}')
    writer = SummaryWriter(run_dir)

    def evaluate(loader):
        model.eval()
        total = 0; s = 0.0
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                s += loss_fn(pred, yb).item() * xb.size(0)
                total += xb.size(0)
        return s / max(1,total)

    def eval_physical(loader):
        model.eval()
        C = Y_train.shape[1]
        abs_sum = torch.zeros(C)
        ss_res = torch.zeros(C)
        sum_y = torch.zeros(C)
        sum_y2 = torch.zeros(C)
        n = 0
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                pred_n = model(xb)
                pred = pred_n.cpu() * std_y + mu_y
                true = yb.cpu() * std_y + mu_y
                err = pred - true
                abs_sum += err.abs().sum(0)
                ss_res += (err**2).sum(0)
                sum_y += true.sum(0)
                sum_y2 += (true**2).sum(0)
                n += true.shape[0]
        mae = abs_sum / max(1,n)
        mean_y = sum_y / max(1,n)
        ss_tot = sum_y2 - n*(mean_y**2)
        r2 = 1 - ss_res/(ss_tot + 1e-12)
        return mae, r2

    best = float('inf')
    for ep in range(args.epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); pred = model(xb); loss = loss_fn(pred, yb); loss.backward(); opt.step()
        val = evaluate(val_loader); train = evaluate(train_loader)
        writer.add_scalar('Loss/Train', train, ep); writer.add_scalar('Loss/Val', val, ep)
        mae_val, r2_val = eval_physical(val_loader)
        labels = ['F1','F2','F3','F4']
        for i in range(mae_val.numel()):
            writer.add_scalar(f'Val/MAE_physical/{labels[i] if i < len(labels) else f"ch{i}"}', mae_val[i].item(), ep)
            writer.add_scalar(f'Val/R2_physical/{labels[i] if i < len(labels) else f"ch{i}"}', r2_val[i].item(), ep)
        if val < best:
            best = val
            torch.save({'model': model.state_dict(), 'mu_x': mu_x, 'std_x': std_x, 'mu_y': mu_y, 'std_y': std_y}, os.path.join(run_dir,'best.pt'))
        print(f"[Epoch {ep}] Train {train:.4f} | Val {val:.4f}")

    # Test
    ckpt = torch.load(os.path.join(run_dir,'best.pt'), map_location=device)
    model.load_state_dict(ckpt['model'])
    test = evaluate(test_loader)
    mae_test, r2_test = eval_physical(test_loader)
    for i in range(mae_test.numel()):
        label = ['F1','F2','F3','F4'][i] if i < 4 else f'ch{i}'
        writer.add_scalar(f'Test/MAE_physical/{label}', mae_test[i].item(), 0)
        writer.add_scalar(f'Test/R2_physical/{label}', r2_test[i].item(), 0)
    writer.add_hparams({'model':'PFNN','lead':args.lead,'harmonics':args.harmonics,'nslices':args.nslices,'hidden':args.hidden},
                       {'hparam/test_mae_zscore': test})
    writer.close()
    print(f"[Test] MAE(zscore): {test:.4f} | MAE_phys: {mae_test.tolist()} | R2_phys: {r2_test.tolist()}")


if __name__ == '__main__':
    main()
