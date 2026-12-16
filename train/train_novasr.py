"""Train & export NovaSR ONNX matching ai_sr.py (16 kHz -> 48 kHz, len = 3*N - 4)."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_common import (
    LightweightSpectralDiscriminator,
    MelPerceptualLoss,
    MultiResolutionSTFTLoss,
    PairedWavDataset,
    export_onnx_compat,
    feature_matching_loss,
    hinge_disc_loss,
    hinge_gen_loss,
    is_cuda_oom,
    resolve_amp_dtype,
    verify_onnx_io,
)


class _Snake1D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (1.0 / (self.alpha + 1e-8)) * torch.sin(self.alpha * x).square()


class _ResBlock1D(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.a1 = _Snake1D(channels)
        self.c2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.a2 = _Snake1D(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(self.a1(x))
        h = self.c2(self.a2(h))
        return x + h


class NovaSRNet(nn.Module):
    """Lightweight 16 kHz -> 48 kHz waveform upsampler matching models/novasr.onnx I/O."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.in_conv = nn.Conv1d(1, channels, 7, padding=3)
        self.up = nn.ConvTranspose1d(channels, channels, kernel_size=6, stride=3, padding=2)
        self.blocks = nn.Sequential(
            _ResBlock1D(channels, dilation=1),
            _ResBlock1D(channels, dilation=3),
            _ResBlock1D(channels, dilation=5),
        )
        self.out_conv = nn.Conv1d(channels, 1, 7, padding=3)

    def forward(self, audio_16k: torch.Tensor) -> torch.Tensor:
        # audio_16k: [B, 1, N] -> audio_48k: [B, 1, 3*N - 4]
        n_out = audio_16k.shape[-1] * 3 - 4
        base = F.interpolate(audio_16k, scale_factor=3.0, mode="linear", align_corners=False)
        h = self.up(F.gelu(self.in_conv(audio_16k)))
        h = self.blocks(h)
        res = self.out_conv(h)
        return base[:, :, :n_out] + res[:, :, :n_out]


def _downsample_48k_to_16k(wav_48k: torch.Tensor) -> torch.Tensor:
    return F.interpolate(wav_48k, scale_factor=1.0 / 3.0, mode="linear", align_corners=False)


def export_onnx(model: nn.Module, out_path: Path, device: torch.device) -> None:
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_in = 16000
    dummy = torch.randn(2, 1, n_in, device=device)
    export_onnx_compat(
        model,
        (dummy,),
        out_path,
        input_names=["audio_16k"],
        output_names=["audio_48k"],
        dynamic_axes={"audio_16k": {0: "batch", 2: "samples"}, "audio_48k": {0: "batch", 2: "out_samples"}},
        opset_version=17,
    )
    verify_onnx_io(
        out_path,
        {"audio_16k": dummy.cpu().numpy()},
        [(2, 1, 3 * n_in - 4)],
    )
    print(f"Exported and verified {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train NovaSR & export models/novasr.onnx")
    ap.add_argument("--dataset-dir", required=True, type=Path)
    ap.add_argument("--save-dir", default=Path("checkpoints/novasr"), type=Path)
    ap.add_argument("--export-onnx", default=Path("models/novasr.onnx"), type=Path)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--crop-samples", type=int, default=96000)
    ap.add_argument("--channels", type=int, default=64)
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

    model = NovaSRNet(channels=args.channels).to(device)
    mr_stft = MultiResolutionSTFTLoss().to(device)
    mel_loss = MelPerceptualLoss(sample_rate=48000).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    disc = LightweightSpectralDiscriminator().to(device) if args.use_gan else None
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, weight_decay=1e-4) if disc is not None else None

    def _compute_loss(deg_b: torch.Tensor, cln_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
        deg_16 = _downsample_48k_to_16k(deg_b)
        with ctx:
            pred_48 = model(deg_16)
        pred_f = pred_48.float()
        tgt = cln_b[:, :, : pred_f.shape[-1]].float()
        loss = 2.0 * F.l1_loss(pred_f, tgt) + mr_stft(pred_f, tgt)
        if args.mel_weight > 0.0:
            loss = loss + args.mel_weight * mel_loss(pred_f, tgt)
        return loss, pred_f, tgt

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    cur_micro_bs = args.batch_size

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for deg, cln in train_dl:
            deg_b = deg.to(device)
            cln_b = cln.to(device)
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    bs = deg_b.shape[0]
                    n_splits = max(1, (bs + cur_micro_bs - 1) // cur_micro_bs)
                    step_loss = 0.0
                    wav_prs: list[torch.Tensor] = []
                    wav_gts: list[torch.Tensor] = []
                    for s_idx in range(n_splits):
                        st = s_idx * cur_micro_bs
                        en = min(bs, st + cur_micro_bs)
                        loss_m, w_pr, w_gt = _compute_loss(deg_b[st:en], cln_b[st:en])
                        if disc is not None and args.gan_weight > 0.0:
                            fake_logits, fake_feats = disc(w_pr)
                            with torch.no_grad():
                                _rl, real_feats = disc(w_gt)
                            loss_m = loss_m + args.gan_weight * (
                                hinge_gen_loss(fake_logits) + 2.0 * feature_matching_loss(real_feats, fake_feats)
                            )
                        scaler.scale(loss_m / float(n_splits)).backward()
                        step_loss += float(loss_m.item()) / float(n_splits)
                        if disc is not None:
                            wav_prs.append(w_pr.detach())
                            wav_gts.append(w_gt.detach())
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
                    if cur_micro_bs > 1:
                        cur_micro_bs = max(1, cur_micro_bs // 2)
                        print(f"[OOM Recovery] Reduced micro_batch_size -> {cur_micro_bs}")
                    else:
                        raise
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for deg, cln in val_dl:
                loss_v, _, _ = _compute_loss(deg.to(device), cln.to(device))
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
