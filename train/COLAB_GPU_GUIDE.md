# Hướng dẫn Train 3 AI (`AP-BWE`, `NovaSR`, `Apollo`) trên Google Colab GPU

> Trước khi chạy: vào **Runtime (Thời gian chạy) → Change runtime type (Thay đổi loại thời gian chạy) → chọn GPU (`T4` / `L4` / `A100`) → bấm Save (Lưu)**.  
> Nếu đã có sẵn `apbwe.onnx` và `novasr.onnx` trong `MyDrive/Mp3ToFlac_models/`, bạn chỉ cần chạy **Cell 1 → Cell 2 → bỏ qua Cell 3 & 4 → chạy thẳng Cell 5** cho `Apollo`.

---

## Cell 1 — Kết nối Google Drive, kiểm tra GPU & cài ONNX Runtime

```python
from google.colab import drive
drive.mount("/content/drive")

!nvidia-smi
!pip install -q onnx onnxruntime
!ls -lh "/content/drive/MyDrive/Mp3ToFlac_models/" 2>/dev/null || true
```

---

## Cell 2 — Giải nén, dọn file phụ & tự vá script tại chỗ

*(Đảm bảo đã tạo shortcut `AudioTrain` vào `My Drive` nếu thư mục nằm trong `Shared with me`.)*

```python
!mkdir -p /content/work /content/music_48k "/content/drive/MyDrive/Mp3ToFlac_models"

!unzip -oq "/content/drive/MyDrive/AudioTrain/train.zip" -d /content/work
!unzip -oq "/content/drive/MyDrive/AudioTrain/music_48k.zip" -d /content/music_48k

# Xóa .txt / .lrc / .json thừa để tiết kiệm dung lượng ổ đĩa
!find /content/music_48k -type f \( -name "*.txt" -o -name "*.lrc" -o -name "*.json" \) -delete

# Tự vá train_novasr.py, train_apbwe.py, train_apollo.py (shape + dynamo=False)
import pathlib

p_nova = pathlib.Path("/content/work/train/train_novasr.py")
s_nova = p_nova.read_text(encoding="utf-8")
old_fwd = """    def forward(self, audio_16k: torch.Tensor) -> torch.Tensor:
        # audio_16k: [B, 1, N] -> audio_48k: [B, 1, 3*N - 4]
        base = F.interpolate(audio_16k, scale_factor=3.0, mode="linear", align_corners=False)
        h = self.up(F.gelu(self.in_conv(audio_16k)))
        h = self.blocks(h)
        out = base + self.out_conv(h)
        return out[:, :, :-3] if out.shape[-1] == audio_16k.shape[-1] * 3 - 1 else out[:, :, : audio_16k.shape[-1] * 3 - 4]"""
new_fwd = """    def forward(self, audio_16k: torch.Tensor) -> torch.Tensor:
        # audio_16k: [B, 1, N] -> audio_48k: [B, 1, 3*N - 4]
        n_out = audio_16k.shape[-1] * 3 - 4
        base = F.interpolate(audio_16k, scale_factor=3.0, mode="linear", align_corners=False)
        h = self.up(F.gelu(self.in_conv(audio_16k)))
        h = self.blocks(h)
        res = self.out_conv(h)
        return base[:, :, :n_out] + res[:, :, :n_out]"""
if old_fwd in s_nova:
    s_nova = s_nova.replace(old_fwd, new_fwd, 1)
p_nova.write_text(s_nova, encoding="utf-8")

for name in ("train_apbwe.py", "train_novasr.py", "train_apollo.py"):
    p = pathlib.Path("/content/work/train") / name
    txt = p.read_text(encoding="utf-8")
    if "dynamo=False" not in txt:
        p.write_text(txt.replace("opset_version=17,", "opset_version=17, dynamo=False,", 1), encoding="utf-8")

print("Giải nén & vá script xong!")
!df -h /content
```

---

## Cell 3 — Tạo dataset 48 kHz (cho `AP-BWE` và `NovaSR`)

```bash
!python /content/work/train/prepare_dataset.py \
  --input-dir "/content/music_48k" \
  --output-dir "/content/music_48k_ds" \
  --profile mixed \
  --sr 48000 \
  --segs-per-track 1
```

---

## Cell 4 — Train `AP-BWE` & `NovaSR` trên GPU, lưu thẳng về Drive

```bash
!python /content/work/train/train_apbwe.py \
  --dataset-dir "/content/music_48k_ds" \
  --save-dir "/content/checkpoints/apbwe" \
  --epochs 35 \
  --batch-size 16 \
  --amp auto \
  --grad-checkpoint \
  --mel-weight 0.3 \
  --export-onnx "/content/drive/MyDrive/Mp3ToFlac_models/apbwe.onnx"

!python /content/work/train/train_novasr.py \
  --dataset-dir "/content/music_48k_ds" \
  --save-dir "/content/checkpoints/novasr" \
  --epochs 35 \
  --batch-size 8 \
  --amp auto \
  --mel-weight 0.3 \
  --export-onnx "/content/drive/MyDrive/Mp3ToFlac_models/novasr.onnx"
```

---

## Cell 5 — Tạo dataset 44.1 kHz & Train `Apollo` (`batch-size 2` cho T4 15 GB)

```bash
!rm -rf /content/music_48k_ds

!python /content/work/train/prepare_dataset.py \
  --input-dir "/content/music_48k" \
  --output-dir "/content/music_44k_ds" \
  --profile mixed \
  --sr 44100 \
  --segs-per-track 1

!python /content/work/train/train_apollo.py \
  --dataset-dir "/content/music_44k_ds" \
  --save-dir "/content/checkpoints/apollo" \
  --epochs 25 \
  --batch-size 2 \
  --amp auto \
  --grad-checkpoint \
  --mel-weight 0.3 \
  --export-onnx "/content/drive/MyDrive/Mp3ToFlac_models/apollo.onnx"

# (Tùy chọn: thêm --use-gan --gan-weight 0.05 ở cả 3 lệnh trên để tăng độ sắc nét dải cao; OOM tự động chia nhỏ batch)

!ls -lh "/content/drive/MyDrive/Mp3ToFlac_models/"
```

---

## Tùy chọn thêm: Train 3 AI nhóm 1 (`FlashSR`, `GTCRN`, `DeReverb`)

*(Nhớ nén lại `train.zip` từ thư mục `train/` mới nhất trên máy rồi upload lên `AudioTrain` trước khi chạy 2 cell dưới.)*

### Cell 6 — Train `FlashSR` & `GTCRN` (dùng dataset `/content/music_48k_ds`)

```bash
!python /content/work/train/train_flashsr.py \
  --dataset-dir "/content/music_48k_ds" \
  --save-dir "/content/checkpoints/flashsr" \
  --epochs 30 \
  --batch-size 8 \
  --export-onnx "/content/drive/MyDrive/Mp3ToFlac_models/flashsr.onnx"

!python /content/work/train/train_gtcrn.py \
  --dataset-dir "/content/music_48k_ds" \
  --save-dir "/content/checkpoints/gtcrn" \
  --epochs 25 \
  --batch-size 16 \
  --export-onnx "/content/drive/MyDrive/Mp3ToFlac_models/gtcrn.onnx"
```

### Cell 7 — Train `DeReverb` (dùng dataset `/content/music_44k_ds`)

```bash
!python /content/work/train/train_dereverb.py \
  --dataset-dir "/content/music_44k_ds" \
  --save-dir "/content/checkpoints/dereverb" \
  --epochs 20 \
  --batch-size 2 \
  --export-onnx "/content/drive/MyDrive/Mp3ToFlac_models/Reverb_HQ_By_FoxJoy.onnx"
```

---

## Sau khi xong

Tải các file `.onnx` (`apbwe.onnx`, `novasr.onnx`, `apollo.onnx`, và tùy chọn `flashsr.onnx`, `gtcrn.onnx`, `Reverb_HQ_By_FoxJoy.onnx`) từ `Google Drive / Mp3ToFlac_models/` về chép đè vào thư mục `models/` của tool.
