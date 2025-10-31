#!/usr/bin/env python3
"""
Export a trained PFNN (PRSSM) checkpoint to TorchScript, along with
the pre/post normalization statistics for deployment (e.g., Isaac Sim).

Usage:
  python export_pfnn_prssm.py --ckpt runs/<your_run>/best.pt \
                              --out exports

Outputs:
  - <out>/pfnn_prssm_ts.pt     (TorchScript model)
  - <out>/prenorm_stats.pt     (dict with mu_x, std_x, mu_y, std_y)

Notes:
  - Input format expected by the exported model:
      x shape (B, D), where the last column is phase in [0,1), and the
      first D-1 columns are static features (z-scored at runtime).
  - Output is in normalized space; use saved stats to map back to
      physical space: y_phys = y_pred * std_y + mu_y
"""

import os
import sys
import argparse
import torch


def infer_model_dims(state: dict) -> tuple[int, int, int, int]:
    """Infer (in_dim, out_dim, nslices, hidden) from state dict shapes."""
    try:
        W1 = state['W1']   # (nslices, hidden, d_static)
        W2 = state['W2']   # (nslices, out_dim, hidden)
    except KeyError as e:
        raise KeyError(f"Checkpoint missing key: {e}. Is this a PFNN checkpoint?")
    nslices = W1.shape[0]
    hidden = W1.shape[1]
    d_static = W1.shape[2]
    out_dim = W2.shape[1]
    in_dim = d_static + 1  # +1 phase column
    return in_dim, out_dim, nslices, hidden


def main():
    parser = argparse.ArgumentParser(description='Export PFNN (PRSSM) to TorchScript with stats.')
    parser.add_argument('--ckpt', required=True, type=str, help='Path to best.pt checkpoint produced by train_prssm_pfnn.py')
    parser.add_argument('--out', type=str, default='exports', help='Output directory (default: exports)')
    args = parser.parse_args()

    ckpt_path = os.path.abspath(args.ckpt)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    # Ensure local import works when executed anywhere
    this_dir = os.path.dirname(os.path.abspath(__file__))
    if this_dir not in sys.path:
        sys.path.append(this_dir)

    # Lazy import PFNN
    try:
        from simple_pfnn import PFNN  # type: ignore
    except Exception as e:
        raise RuntimeError(f"Cannot import PFNN from simple_pfnn.py: {e}")

    # Load checkpoint
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if not isinstance(ckpt, dict) or 'model' not in ckpt:
        raise ValueError('Invalid checkpoint: missing model state_dict under key "model"')

    state = ckpt['model']
    mu_x = ckpt.get('mu_x'); std_x = ckpt.get('std_x')
    mu_y = ckpt.get('mu_y'); std_y = ckpt.get('std_y')
    for name, tensor in [('mu_x', mu_x), ('std_x', std_x), ('mu_y', mu_y), ('std_y', std_y)]:
        if tensor is None:
            raise ValueError(f'Checkpoint missing normalization tensor: {name}')

    # Infer dims and build model
    in_dim, out_dim, nslices, hidden = infer_model_dims(state)
    model = PFNN(in_dim, out_dim, nslices=nslices, hidden=hidden)
    model.load_state_dict(state)
    model.eval()

    # Script and save
    scripted = torch.jit.script(model)
    ts_path = os.path.join(out_dir, 'pfnn_prssm_ts.pt')
    torch.jit.save(scripted, ts_path)
    stats_path = os.path.join(out_dir, 'prenorm_stats.pt')
    torch.save({'mu_x': mu_x, 'std_x': std_x, 'mu_y': mu_y, 'std_y': std_y}, stats_path)

    print('Exported:')
    print('  TorchScript :', ts_path)
    print('  Stats       :', stats_path)
    print(f'  Model dims  : in_dim={in_dim}, out_dim={out_dim}, nslices={nslices}, hidden={hidden}')


if __name__ == '__main__':
    main()

