"""Train & export AP-BWE ONNX matching ai_sr.py (48 kHz, n_fft=1024, hop=80, win=320)."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from train_common import (
    LightweightSpectralDiscriminator,
    MelPerceptualLoss,
    MultiResolutionSTFTLoss,
    PairedWavDataset,
    anti_wrap_phase_loss,
    export_onnx_compat,
    feature_matching_loss,
    hinge_disc_loss,
    hinge_gen_loss,
    is_cuda_oom,
    resolve_amp_dtype,
    verify_onnx_io,
)

_SR = 48000
_NFFT = 1024
_HOP = 80
_WIN = 320


class _ConvNeXt1DBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7) -> None:
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.GroupNorm(1, dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, 1)
        self.pw2 = nn.Conv1d(dim * 2, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.norm(h)
        h = F.gelu(self.pw1(h))
        h = self.pw2(h)
        return x + h


class APBWERestorer(nn.Module):
    """Dual-stream Amplitude-Phase BWE model matching models/apbwe.onnx I/O."""

    def __init__(self, n_bins: int = 513, hidden: int = 256, n_blocks: int = 6, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.use_checkpoint = bool(use_checkpoint)
        self.amp_in = nn.Conv1d(n_bins, hidden, 3, padding=1)
        self.pha_in = nn.Conv1d(n_bins * 2, hidden, 3, padding=1)
        self.amp_blocks = nn.ModuleList([_ConvNeXt1DBlock(hidden) for _ in range(n_blocks)])
        self.pha_blocks = nn.ModuleList([_ConvNeXt1DBlock(hidden) for _ in range(n_blocks)])
        self.amp_head = nn.Conv1d(hidden * 2, n_bins, 3, padding=1)
        self.pha_head = nn.Conv1d(hidden * 2, n_bins * 2, 3, padding=1)

    def forward(self, log_amp: torch.Tensor, pha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # log_amp: [B, 513, T], pha: [B, 513, T]
        pha_feat = torch.cat([torch.cos(pha), torch.sin(pha)], dim=1)
        ha = F.gelu(self.amp_in(log_amp))
        hp = F.gelu(self.pha_in(pha_feat))
        for ba, bp in zip(self.amp_blocks, self.pha_blocks):
            if self.use_checkpoint and self.training and ha.requires_grad:
                ha = checkpoint(ba, ha, use_reentrant=False)
                hp = checkpoint(bp, hp, use_reentrant=False)
            else:
                ha = ba(ha)
                hp = bp(hp)
        fused = torch.cat([ha, hp], dim=1)
        log_amp_wb = log_amp + self.amp_head(fused)
        d_cs = self.pha_head(fused)
        dc, ds = torch.chunk(d_cs, 2, dim=1)
        pha_wb = torch.atan2(torch.sin(pha) + ds, torch.cos(pha) + dc)
        return log_amp_wb, pha_wb


def _stft_apbwe(wav_1ch: torch.Tensor, win: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    spec = torch.stft(wav_1ch, _NFFT, _HOP, _WIN, window=win, center=True, return_complex=True)
    log_amp = torch.log(torch.sqrt(spec.real.square() + spec.imag.square() + 1e-8) + 1e-4)
    pha = torch.atan2(spec.imag, spec.real)
    return log_amp, pha


def _istft_apbwe(log_amp: torch.Tensor, pha: torch.Tensor, win: torch.Tensor, length: int) -> torch.Tensor:
    amp = torch.exp(torch.clamp(log_amp, -20.0, 10.0))
    spec = torch.complex(amp * torch.cos(pha), amp * torch.sin(pha))
    return torch.istft(spec, _NFFT, _HOP, _WIN, window=win, center=True, length=length)


def export_onnx(model: nn.Module, out_path: Path, device: torch.device) -> None:
    model.eval()
    if hasattr(model, "use_checkpoint"):
        model.use_checkpoint = False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d_amp = torch.randn(2, 513, 128, device=device)
    d_pha = torch.randn(2, 513, 128, device=device)
    export_onnx_compat(
        model,
        (d_amp, d_pha),
        out_path,
        input_names=["log_amp", "pha"],
        output_names=["log_amp_wb", "pha_wb"],
        dynamic_axes={
            "log_amp": {0: "batch", 2: "frames"},
            "pha": {0: "batch", 2: "frames"},
            "log_amp_wb": {0: "batch", 2: "frames"},
            "pha_wb": {0: "batch", 2: "frames"},
        },
        opset_version=17,
    )
    verify_onnx_io(
        out_path,
        {"log_amp": d_amp.cpu().numpy(), "pha": d_pha.cpu().numpy()},
        [(2, 513, 128), (2, 513, 128)],
    )
    print(f"Exported and verified {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train AP-BWE & export models/apbwe.onnx")
    ap.add_argument("--dataset-dir", required=True, type=Path)
    ap.add_argument("--save-dir", default=Path("checkpoints/apbwe"), type=Path)
    ap.add_argument("--export-onnx", default=Path("models/apbwe.onnx"), type=Path)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--crop-samples", type=int, default=96000)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--amp", choices=("auto", "fp16", "bf16", "off"), default="auto")
    ap.add_argument("--mel-weight", type=float, default=0.3)
    ap.add_argument("--use-gan", action="store_true")
    ap.add_argument("--gan-weight", type=float, default=0.05)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_amp_dtype(device, args.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    train_ds = PairedWavDataset(args.dataset_dir, split="train", crop_samples=args.crop_samples, mono=True)
    val_ds = PairedWavDataset(args.dataset_dir, split="val", crop_samples=args.crop_samples, mono=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = APBWERestorer(hidden=args.hidden, n_blocks=args.blocks, use_checkpoint=args.grad_checkpoint).to(device)
    mr_stft = MultiResolutionSTFTLoss().to(device)
    mel_loss = MelPerceptualLoss(sample_rate=_SR).to(device)
    win = torch.hann_window(_WIN, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    disc = LightweightSpectralDiscriminator().to(device) if args.use_gan else None
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, weight_decay=1e-4) if disc is not None else None

    def _compute_loss(deg_1: torch.Tensor, cln_1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
        la_in, ph_in = _stft_apbwe(deg_1, win)
        la_gt, ph_gt = _stft_apbwe(cln_1, win)
        with ctx:
            la_pr, ph_pr = model(la_in, ph_in)
        wav_pr = _istft_apbwe(la_pr.float(), ph_pr.float(), win, cln_1.shape[-1])
        loss = (
            2.0 * F.l1_loss(la_pr.float(), la_gt.float())
            + 0.5 * anti_wrap_phase_loss(ph_pr.float(), ph_gt.float())
            + 1.0 * mr_stft(wav_pr, cln_1.float())
        )
        if args.mel_weight > 0.0:
            loss = loss + args.mel_weight * mel_loss(wav_pr, cln_1.float())
        return loss, wav_pr

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    cur_micro_bs = args.batch_size

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for deg, cln in train_dl:
            deg_1 = deg.squeeze(1).to(device)
            cln_1 = cln.squeeze(1).to(device)
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    bs = deg_1.shape[0]
                    n_splits = max(1, (bs + cur_micro_bs - 1) // cur_micro_bs)
                    step_loss = 0.0
                    wav_prs: list[torch.Tensor] = []
                    wav_gts: list[torch.Tensor] = []
                    for s_idx in range(n_splits):
                        st = s_idx * cur_micro_bs
                        en = min(bs, st + cur_micro_bs)
                        loss_m, w_pr = _compute_loss(deg_1[st:en], cln_1[st:en])
                        if disc is not None and args.gan_weight > 0.0:
                            fake_logits, fake_feats = disc(w_pr)
                            with torch.no_grad():
                                _rl, real_feats = disc(cln_1[st:en].float())
                            loss_m = loss_m + args.gan_weight * (
                                hinge_gen_loss(fake_logits) + 2.0 * feature_matching_loss(real_feats, fake_feats)
                            )
                        scaler.scale(loss_m / float(n_splits)).backward()
                        step_loss += float(loss_m.item()) / float(n_splits)
                        if disc is not None:
                            wav_prs.append(w_pr.detach())
                            wav_gts.append(cln_1[st:en].float().detach())
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()

                    if disc is not None and opt_d is not None and wav_prs:
                        opt_d.zero_grad(set_to_none=True)
                        r_log, _ = disc(torch.cat(wav_gts, dim=0))
                        f_log, _ = disc(torch.cat(wav_prs, dim=0))
                        hinge_disc_loss(r_log, f_log).backward()
                        opt_d.step()

                    tr_loss += step_loss
                    break
                except Exception as exc:
                    if not is_cuda_oom(exc) or device.type != "cuda":
                        raise
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    model.use_checkpoint = True
                    if cur_micro_bs > 1:
                        cur_micro_bs = max(1, cur_micro_bs // 2)
                        print(f"[OOM Recovery] Enabled grad_checkpoint + reduced micro_batch_size -> {cur_micro_bs}")
                    else:
                        raise
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for deg, cln in val_dl:
                deg_1 = deg.squeeze(1).to(device)
                cln_1 = cln.squeeze(1).to(device)
                loss_v, _ = _compute_loss(deg_1, cln_1)
                val_loss += float(loss_v.item())

        tr_avg = tr_loss / max(1, len(train_dl))
        val_avg = val_loss / max(1, len(val_dl))
        print(f"Epoch {epoch:03d}/{args.epochs:03d} | train={tr_avg:.4f} | val={val_avg:.4f}")
        if val_avg < best_val:
            best_val = val_avg
            torch.save(model.state_dict(), args.save_dir / "best.pt")

    model.load_state_dict(torch.load(args.save_dir / "best.pt", map_location=device))
    export_onnx(model, args.export_onnx, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
