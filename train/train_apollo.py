"""Train & export Apollo Universal ONNX matching ai_apollo.py (44.1 kHz, n_fft=882, hop=441)."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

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
    export_onnx_compat,
    feature_matching_loss,
    hinge_disc_loss,
    hinge_gen_loss,
    is_cuda_oom,
    resolve_amp_dtype,
    verify_onnx_io,
)

_SR = 44100
_NFFT = 882
_HOP = 441


class _FreqTimeBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.conv_t = nn.Conv2d(dim, dim, kernel_size=(1, 5), padding=(0, 2), groups=dim)
        self.conv_f = nn.Conv2d(dim, dim, kernel_size=(5, 1), padding=(2, 0), groups=dim)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv_t(self.norm1(x)))
        h = F.gelu(self.conv_f(h))
        return x + self.pw(h)


class ApolloRestorer(nn.Module):
    """Complex-spectrogram restorer matching models/apollo.onnx I/O [2, 442, T, 2]."""

    def __init__(self, dim: int = 96, n_blocks: int = 6, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.use_checkpoint = bool(use_checkpoint)
        self.in_conv = nn.Conv2d(2, dim, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([_FreqTimeBlock(dim) for _ in range(n_blocks)])
        self.out_conv = nn.Conv2d(dim, 2, kernel_size=3, padding=1)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        # spec: [B, 442, T, 2] -> est_spec: [B, 442, T, 2]
        x = spec.permute(0, 3, 1, 2)  # [B, 2, 442, T]
        h = F.gelu(self.in_conv(x))
        for blk in self.blocks:
            if self.use_checkpoint and self.training and h.requires_grad:
                h = checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        out = x + self.out_conv(h)
        return out.permute(0, 2, 3, 1)


def _stft_apollo(wav_2ch: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    b, c, n = wav_2ch.shape
    flat = wav_2ch.reshape(b * c, n)
    sp = torch.stft(flat.float(), _NFFT, _HOP, _NFFT, window=win, center=True, return_complex=True)
    return torch.stack([sp.real, sp.imag], dim=-1)


def _istft_apollo(spec: torch.Tensor, win: torch.Tensor, length: int) -> torch.Tensor:
    sp = torch.complex(spec[..., 0].float(), spec[..., 1].float())
    return torch.istft(sp, _NFFT, _HOP, _NFFT, window=win, center=True, length=length)


def export_onnx(model: nn.Module, out_path: Path, device: torch.device) -> None:
    model.eval()
    if hasattr(model, "use_checkpoint"):
        model.use_checkpoint = False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(2, 442, 101, 2, device=device)
    export_onnx_compat(
        model,
        (dummy,),
        out_path,
        input_names=["spec"],
        output_names=["est_spec"],
        dynamic_axes={"spec": {2: "frames"}, "est_spec": {2: "frames"}},
        opset_version=17,
    )
    verify_onnx_io(
        out_path,
        {"spec": dummy.cpu().numpy()},
        [(2, 442, 101, 2)],
    )
    print(f"Exported and verified {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Apollo Universal & export models/apollo.onnx")
    ap.add_argument("--dataset-dir", required=True, type=Path)
    ap.add_argument("--save-dir", default=Path("checkpoints/apollo"), type=Path)
    ap.add_argument("--export-onnx", default=Path("models/apollo.onnx"), type=Path)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--crop-samples", type=int, default=88200)
    ap.add_argument("--dim", type=int, default=96)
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

    train_ds = PairedWavDataset(args.dataset_dir, split="train", crop_samples=args.crop_samples, mono=False)
    val_ds = PairedWavDataset(args.dataset_dir, split="val", crop_samples=args.crop_samples, mono=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = ApolloRestorer(dim=args.dim, n_blocks=args.blocks, use_checkpoint=args.grad_checkpoint).to(device)
    mr_stft = MultiResolutionSTFTLoss().to(device)
    mel_loss = MelPerceptualLoss(sample_rate=_SR).to(device)
    win = torch.hann_window(_NFFT, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    disc = LightweightSpectralDiscriminator().to(device) if args.use_gan else None
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, weight_decay=1e-4) if disc is not None else None

    def _compute_loss(deg_b: torch.Tensor, cln_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
        sp_in = _stft_apollo(deg_b, win)
        sp_gt = _stft_apollo(cln_b, win)
        with ctx:
            sp_pr = model(sp_in)
        wav_pr = _istft_apollo(sp_pr, win, cln_b.shape[-1])
        wav_gt = cln_b.reshape(-1, cln_b.shape[-1]).float()
        loss = 2.0 * F.l1_loss(sp_pr.float(), sp_gt.float()) + mr_stft(wav_pr, wav_gt)
        if args.mel_weight > 0.0:
            loss = loss + args.mel_weight * mel_loss(wav_pr, wav_gt)
        return loss, wav_pr, wav_gt

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    cur_micro_bs = args.batch_size

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for deg, cln in train_dl:
            deg = deg.to(device)
            cln = cln.to(device)
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    bs = deg.shape[0]
                    n_splits = max(1, (bs + cur_micro_bs - 1) // cur_micro_bs)
                    step_loss = 0.0
                    wav_prs: list[torch.Tensor] = []
                    wav_gts: list[torch.Tensor] = []
                    for s_idx in range(n_splits):
                        st = s_idx * cur_micro_bs
                        en = min(bs, st + cur_micro_bs)
                        loss_m, w_pr, w_gt = _compute_loss(deg[st:en], cln[st:en])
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
                        d_loss = hinge_disc_loss(r_log, f_log)
                        d_loss.backward()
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
                    elif deg.shape[-1] > 22050:
                        half_n = (deg.shape[-1] // 2 // _HOP) * _HOP
                        deg = deg[:, :, :half_n]
                        cln = cln[:, :, :half_n]
                        print(f"[OOM Recovery] Halved temporal crop -> {half_n} samples")
                    else:
                        raise
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for deg, cln in val_dl:
                deg = deg.to(device)
                cln = cln.to(device)
                loss_v, _, _ = _compute_loss(deg, cln)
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
