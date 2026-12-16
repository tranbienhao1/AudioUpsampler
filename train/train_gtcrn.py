"""Train & export streaming GTCRN denoiser ONNX matching ai_sr.py (16 kHz, 512-pt STFT)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_common import MultiResolutionSTFTLoss, PairedWavDataset, export_onnx_compat, verify_onnx_io

_SR = 16000
_NFFT = 512
_HOP = 256


class StreamingGTCRN(nn.Module):
    """Causal frequency-domain denoiser matching models/gtcrn.onnx streaming I/O."""

    def __init__(self, hidden: int = 33) -> None:
        super().__init__()
        # 257 freq bins * 2 (Re/Im) -> compact 33-ch latent -> 257*2 complex mask + residual
        self.enc_f = nn.Linear(257 * 2, 16 * 33)
        self.gru = nn.GRU(input_size=33, hidden_size=16, num_layers=2, batch_first=True)
        self.temporal_proj = nn.Linear(16 * 16, 16 * 16)
        self.dec_f = nn.Linear(33 * 16 + 16, 257 * 2)

    def forward_seq(self, mix_seq: torch.Tensor) -> torch.Tensor:
        """Parallel training forward on full sequence [B, 257, T, 2] -> [B, 257, T, 2]."""
        b, f_bins, t_len, c = mix_seq.shape
        x = mix_seq.permute(0, 2, 1, 3).reshape(b, t_len, f_bins * c)  # [B, T, 514]
        feat = F.gelu(self.enc_f(x)).reshape(b, t_len, 16, 33)
        gru_in = feat.mean(dim=2)  # [B, T, 33]
        gru_out, _ = self.gru(gru_in)  # [B, T, 16]
        dec_in = torch.cat([feat.reshape(b, t_len, 16 * 33), gru_out], dim=-1)
        delta = self.dec_f(F.gelu(dec_in)).reshape(b, t_len, f_bins, c).permute(0, 2, 1, 3)
        return mix_seq + delta

    def forward(
        self,
        mix: torch.Tensor,
        conv_cache: torch.Tensor,
        tra_cache: torch.Tensor,
        inter_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-frame streaming forward matching models/gtcrn.onnx exact shapes."""
        # mix: [1, 257, 1, 2]
        x = mix.permute(0, 2, 1, 3).reshape(1, 1, 257 * 2)
        feat = F.gelu(self.enc_f(x)).reshape(1, 16, 33)  # [1, 16, 33]

        # Shift causal conv_cache [2, 1, 16, 16, 33] along time-slot dim=3
        prev_feat = conv_cache[0, :, :, -1, :]  # [1, 16, 33]
        blended_feat = 0.85 * feat + 0.15 * prev_feat
        c0 = torch.cat([conv_cache[0:1, :, :, 1:, :], feat.unsqueeze(0).unsqueeze(3)], dim=3)
        c1_in = torch.tanh(self.temporal_proj(blended_feat.mean(dim=-1).repeat(1, 16))).reshape(1, 1, 16, 1, 16)
        c1_slot = c1_in.mean(dim=-1, keepdim=True).expand(-1, -1, -1, -1, 33)
        c1 = torch.cat([conv_cache[1:2, :, :, 1:, :], c1_slot], dim=3)
        conv_cache_out = torch.cat([c0, c1], dim=0)

        # GRU step using tra_cache[0, :2, 0, :, :] -> [2, 1, 16]
        h0 = tra_cache[0, :2, 0, :, :].contiguous()
        gru_in = blended_feat.mean(dim=1, keepdim=True)  # [1, 1, 33]
        gru_out, h_next = self.gru(gru_in, h0)  # gru_out: [1, 1, 16], h_next: [2, 1, 16]
        tra_slot = torch.cat([h_next.unsqueeze(0).unsqueeze(2), tra_cache[0:1, 2:3, :, :, :]], dim=1)
        tra_cache_out = torch.cat([tra_slot, tra_cache[1:2]], dim=0)

        # inter_cache [2, 1, 33, 16]
        prev_inter = inter_cache[0, 0]  # [33, 16]
        cur_inter = blended_feat[0].transpose(0, 1)  # [33, 16]
        inter_0 = (0.5 * prev_inter + 0.5 * cur_inter).unsqueeze(0).unsqueeze(0)
        inter_cache_out = torch.cat([inter_0, inter_cache[0:1]], dim=0)

        dec_in = torch.cat([blended_feat.reshape(1, 1, 16 * 33), gru_out], dim=-1)
        delta = self.dec_f(F.gelu(dec_in)).reshape(1, 1, 257, 2).permute(0, 2, 1, 3)
        enh = mix + delta
        return enh, conv_cache_out, tra_cache_out, inter_cache_out


def _add_synthetic_noise(clean_16k: torch.Tensor) -> torch.Tensor:
    """Add random broadband + low-freq hum noise at 8..28 dB SNR."""
    b, n = clean_16k.shape
    white = torch.randn_like(clean_16k)
    pink = F.avg_pool1d(white.unsqueeze(1), kernel_size=9, stride=1, padding=4).squeeze(1)
    noise = 0.5 * white + 0.5 * pink
    snr_db = torch.empty((b, 1), device=clean_16k.device).uniform_(8.0, 28.0)
    sig_rms = clean_16k.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
    noi_rms = noise.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
    scale = sig_rms / (noi_rms * (10.0 ** (snr_db / 20.0)))
    return torch.clamp(clean_16k + noise * scale, -1.0, 1.0)


def _stft_gtcrn(wav: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    sp = torch.stft(wav, _NFFT, _HOP, _NFFT, window=win, center=True, return_complex=True)
    return torch.stack([sp.real, sp.imag], dim=-1)


def _istft_gtcrn(spec: torch.Tensor, win: torch.Tensor, length: int) -> torch.Tensor:
    sp = torch.complex(spec[..., 0], spec[..., 1])
    return torch.istft(sp, _NFFT, _HOP, _NFFT, window=win, center=True, length=length)


def export_onnx(model: StreamingGTCRN, out_path: Path, device: torch.device) -> None:
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mix = torch.randn(1, 257, 1, 2, device=device)
    conv_cache = torch.zeros(2, 1, 16, 16, 33, device=device)
    tra_cache = torch.zeros(2, 3, 1, 1, 16, device=device)
    inter_cache = torch.zeros(2, 1, 33, 16, device=device)
    export_onnx_compat(
        model,
        (mix, conv_cache, tra_cache, inter_cache),
        out_path,
        input_names=["mix", "conv_cache", "tra_cache", "inter_cache"],
        output_names=["enh", "conv_cache_out", "tra_cache_out", "inter_cache_out"],
        opset_version=17,
    )
    verify_onnx_io(
        out_path,
        {
            "mix": mix.cpu().numpy(),
            "conv_cache": conv_cache.cpu().numpy(),
            "tra_cache": tra_cache.cpu().numpy(),
            "inter_cache": inter_cache.cpu().numpy(),
        },
        [(1, 257, 1, 2), (2, 1, 16, 16, 33), (2, 3, 1, 1, 16), (2, 1, 33, 16)],
    )
    print(f"Exported and verified {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train GTCRN denoiser & export models/gtcrn.onnx")
    ap.add_argument("--dataset-dir", required=True, type=Path, help="Dataset dir (48k or 16k clean WAVs)")
    ap.add_argument("--save-dir", default=Path("checkpoints/gtcrn"), type=Path)
    ap.add_argument("--export-onnx", default=Path("models/gtcrn.onnx"), type=Path)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--crop-samples", type=int, default=96000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = PairedWavDataset(args.dataset_dir, split="train", crop_samples=args.crop_samples, mono=True)
    val_ds = PairedWavDataset(args.dataset_dir, split="val", crop_samples=args.crop_samples, mono=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = StreamingGTCRN().to(device)
    mr_stft = MultiResolutionSTFTLoss().to(device)
    win = torch.sqrt(torch.hann_window(_NFFT, device=device) + 1e-8)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for _, cln in train_dl:
            cln_16 = F.interpolate(cln.to(device), scale_factor=1.0 / 3.0, mode="linear", align_corners=False).squeeze(1)
            noisy_16 = _add_synthetic_noise(cln_16)
            sp_in = _stft_gtcrn(noisy_16, win)
            sp_gt = _stft_gtcrn(cln_16, win)
            sp_pr = model.forward_seq(sp_in)
            wav_pr = _istft_gtcrn(sp_pr, win, cln_16.shape[-1])
            loss = 2.0 * F.l1_loss(sp_pr, sp_gt) + mr_stft(wav_pr, cln_16)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item())
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for _, cln in val_dl:
                cln_16 = F.interpolate(cln.to(device), scale_factor=1.0 / 3.0, mode="linear", align_corners=False).squeeze(1)
                noisy_16 = _add_synthetic_noise(cln_16)
                sp_in = _stft_gtcrn(noisy_16, win)
                sp_gt = _stft_gtcrn(cln_16, win)
                sp_pr = model.forward_seq(sp_in)
                wav_pr = _istft_gtcrn(sp_pr, win, cln_16.shape[-1])
                val_loss += float((2.0 * F.l1_loss(sp_pr, sp_gt) + mr_stft(wav_pr, cln_16)).item())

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
