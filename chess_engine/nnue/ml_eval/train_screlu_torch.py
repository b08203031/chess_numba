"""Lightweight PyTorch fallback trainer for Stage 1 (768 -> HL)x2 -> OB SCReLU streaming Bullet .bin files."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chess_engine.nnue.nnue_net import (
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_OUTPUT_BUCKETS,
    DEFAULT_QA,
    DEFAULT_QB,
    DEFAULT_SCALE,
    STAGE1_LAYOUT32,
    make_nnue_network,
    save_nnue_network,
)

RECORD_SIZE = 32
RECORD_DTYPE = np.dtype(
    [
        ("occ", "<u8"),
        ("pieces", "u1", 16),
        ("score", "<i2"),
        ("result", "u1"),
        ("king_sq", "u1"),
        ("opp_king_sq", "u1"),
        ("pad", "u1", 3),
    ]
)
# Bullet ChessBoard piece nibble mapping -> (is_opp, pt) where pt in 0..5 (P,N,B,R,Q,K).
_BULLET_LUT = np.full(16, -1, dtype=np.int16)
for _pt in range(6):
    _BULLET_LUT[_pt] = _pt          # own piece (offset 0)
    _BULLET_LUT[8 + _pt] = 6 + _pt  # opp piece (offset 6)


def decode_bullet_batch(raw_records: np.ndarray, ob: int = DEFAULT_OUTPUT_BUCKETS):
    """Decode a batch of 32-byte Bullet ChessBoard records into sparse Chess768 indices & targets."""
    bsz = raw_records.shape[0]
    stm_idx = np.full((bsz, 32), 768, dtype=np.int64)
    ntm_idx = np.full((bsz, 32), 768, dtype=np.int64)
    piece_counts = np.zeros(bsz, dtype=np.int64)
    occ_arr = raw_records["occ"]
    pieces_arr = raw_records["pieces"]

    for i in range(bsz):
        occ = int(occ_arr[i])
        p_bytes = pieces_arr[i]
        slot = 0
        while occ:
            lsb = occ & -occ
            sq = lsb.bit_length() - 1
            bp = int(p_bytes[slot >> 1])
            nib = (bp >> 4) & 0xF if (slot & 1) else (bp & 0xF)
            mapped = int(_BULLET_LUT[nib])
            if mapped >= 0:
                is_opp = 0 if mapped < 6 else 1
                pt = mapped if mapped < 6 else (mapped - 6)
                stm_idx[i, slot] = is_opp * 384 + pt * 64 + sq
                ntm_idx[i, slot] = (1 - is_opp) * 384 + pt * 64 + (sq ^ 56)
            slot += 1
            occ ^= lsb
        piece_counts[i] = max(2, slot)

    divisor = (32 + ob - 1) // ob
    buckets = np.clip((piece_counts - 2) // divisor, 0, ob - 1)
    scores = raw_records["score"].astype(np.float32)
    results = raw_records["result"].astype(np.float32) * 0.5  # 0=loss, 1=draw, 2=win -> 0.0/0.5/1.0
    return stm_idx, ntm_idx, buckets, scores, results


def export_torch_to_nnue(model, out_path: str | Path, *, hidden_size: int, output_buckets: int, qa: int, qb: int, scale: int):
    """Quantize PyTorch weights directly into self-describing net.nnue."""
    import torch

    with torch.no_grad():
        # EmbeddingBag has shape (769, HL); drop padding row 768.
        l0w_f = model.l0.weight[:768].detach().cpu().numpy()
        l0b_f = model.l0_bias.detach().cpu().numpy()
        l1w_f = model.l1.weight.detach().cpu().numpy()  # (OB, 2*HL) matches Bullet transposed layout
        l1b_f = model.l1.bias.detach().cpu().numpy()

    l0w = np.clip(np.rint(l0w_f * qa), -32768, 32767).astype(np.int16)
    l0b = np.clip(np.rint(l0b_f * qa), -32768, 32767).astype(np.int16)
    l1w = np.clip(np.rint(l1w_f * qb), -32768, 32767).astype(np.int16)
    l1b = np.clip(np.rint(l1b_f * (qa * qb)), -32768, 32767).astype(np.int16)
    net = make_nnue_network(
        l0w, l0b, l1w, l1b,
        input_buckets=1,
        hidden_size=hidden_size,
        output_buckets=output_buckets,
        qa=qa,
        qb=qb,
        scale=scale,
        flags=0,
        layout32=STAGE1_LAYOUT32,
        source_path=str(out_path),
    )
    save_nnue_network(out_path, net)
    return net


def main() -> None:
    parser = argparse.ArgumentParser(description="PyTorch fallback SCReLU trainer streaming 32-byte Bullet .bin data.")
    parser.add_argument("data_bin", help="Path to 32-byte Bullet .bin file")
    parser.add_argument("output_nnue", help="Output .nnue path")
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--output-buckets", type=int, default=DEFAULT_OUTPUT_BUCKETS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wdl", type=float, default=0.4)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on records read (0=all)")
    args = parser.parse_args()

    import torch
    import torch.nn as nn

    class SCReLUNet(nn.Module):
        def __init__(self, hl: int, ob: int):
            super().__init__()
            self.l0 = nn.EmbeddingBag(769, hl, mode="sum", padding_idx=768)
            self.l0_bias = nn.Parameter(torch.zeros(hl))
            self.l1 = nn.Linear(2 * hl, ob)
            nn.init.normal_(self.l0.weight, std=0.05)
            self.l0.weight.data[768].zero_()
            nn.init.normal_(self.l1.weight, std=0.05)
            nn.init.zeros_(self.l1.bias)

        def forward(self, stm, ntm, buckets):
            h_s = torch.clamp(self.l0(stm) + self.l0_bias, 0.0, 1.0).square()
            h_n = torch.clamp(self.l0(ntm) + self.l0_bias, 0.0, 1.0).square()
            out = self.l1(torch.cat((h_s, h_n), dim=1))
            return out.gather(1, buckets.unsqueeze(1)).squeeze(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SCReLUNet(args.hidden_size, args.output_buckets).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)

    mm = np.memmap(args.data_bin, dtype=RECORD_DTYPE, mode="r")
    total = len(mm) if args.limit <= 0 else min(len(mm), args.limit)
    print(f"Training PyTorch SCReLU fallback on {total:,} records | device={device}")
    rng = np.random.default_rng(42)

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        perm = rng.permutation(total)
        loss_sum = 0.0
        steps = 0
        for start in range(0, total, args.batch_size):
            idx = perm[start : start + args.batch_size]
            if len(idx) < 2:
                continue
            stm_np, ntm_np, b_np, sc_np, res_np = decode_bullet_batch(mm[idx], args.output_buckets)
            stm_t = torch.from_numpy(stm_np).to(device, non_blocking=True)
            ntm_t = torch.from_numpy(ntm_np).to(device, non_blocking=True)
            b_t = torch.from_numpy(b_np).to(device, non_blocking=True)
            sc_t = torch.from_numpy(sc_np).to(device, non_blocking=True)
            res_t = torch.from_numpy(res_np).to(device, non_blocking=True)
            target = args.wdl * res_t + (1.0 - args.wdl) * torch.sigmoid(sc_t / float(DEFAULT_SCALE))

            opt.zero_grad(set_to_none=True)
            pred = torch.sigmoid(model(stm_t, ntm_t, b_t))
            loss = ((pred - target) ** 2).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                model.l0.weight.data.clamp_(-1.98, 1.98)
                model.l0.weight.data[768].zero_()
                model.l1.weight.data.clamp_(-1.98, 1.98)
            loss_sum += float(loss.detach())
            steps += 1
        sched.step()
        print(f"Epoch {ep:3d}/{args.epochs} | loss={loss_sum / max(1, steps):.6f} | lr={sched.get_last_lr()[0]:.6f} | {time.perf_counter() - t0:.1f}s")

    net = export_torch_to_nnue(
        model, args.output_nnue,
        hidden_size=args.hidden_size,
        output_buckets=args.output_buckets,
        qa=DEFAULT_QA,
        qb=DEFAULT_QB,
        scale=DEFAULT_SCALE,
    )
    print(f"Exported {args.output_nnue}: {net.summary()}")


if __name__ == "__main__":
    main()
