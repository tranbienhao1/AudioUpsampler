# Tự Train & Fine-tune AI cho Audio Upsampler (`AP-BWE`, `NovaSR`, `Apollo`)

Bộ script này cho phép bạn tự tạo bộ dữ liệu nhạc chuẩn từ kho nhạc lossless của riêng mình (nhạc Việt, Vinahouse, EDM, Rap, Ballad...), train lại bằng PyTorch trên GPU NVIDIA (hoặc Google Colab), và export ra file `.onnx` tương thích 100% với tool.

## 1. Chuẩn bị dữ liệu trên Windows (chỉ cần FFmpeg + Python)

Đặt các file nhạc lossless gốc (`.flac`, `.wav`, 48 kHz trở lên) vào một thư mục (ví dụ `D:\LosslessMusic`), rồi chạy:

- **Cho `AP-BWE` & `NovaSR` (48 kHz)**:
  ```powershell
  py train\prepare_dataset.py --input-dir "D:\LosslessMusic" --output-dir "D:\datasets\music_48k" --profile mixed --sr 48000 --seg-sec 8 --segs-per-track 10
  ```
- **Cho `Apollo` (44.1 kHz)**:
  ```powershell
  py train\prepare_dataset.py --input-dir "D:\LosslessMusic" --output-dir "D:\datasets\music_44k" --profile mp3_low --sr 44100 --seg-sec 4 --segs-per-track 12
  ```

Các profile làm suy giảm tín hiệu (`--profile`):
- `youtube_v0`: nén qua `Opus 128k` rồi `LAME MP3 V0` (mô phỏng đúng file tải từ YouTube).
- `mp3_low`: nén ngẫu nhiên `MP3 128k / 160k / 192k`.
- `lowpass_12k`: cắt băng thông `12 kHz -> 48 kHz` đúng domain của `AP-BWE`.
- `mixed`: trộn ngẫu nhiên cả 3 kiểu trên.

## 2. Train trên máy có GPU NVIDIA / Google Colab

Cài thư viện train:
```bash
pip install -r train/requirements_train.txt
```

Chạy train & tự động export + kiểm định ONNX:
- **Train `AP-BWE` (`models/apbwe.onnx`)**:
  ```bash
  python train/train_apbwe.py --dataset-dir /path/to/music_48k --epochs 30 --batch-size 8 --export-onnx models/apbwe.onnx
  ```
- **Train `NovaSR` (`models/novasr.onnx`)**:
  ```bash
  python train/train_novasr.py --dataset-dir /path/to/music_48k --epochs 30 --batch-size 8 --export-onnx models/novasr.onnx
  ```
- **Train `Apollo` (`models/apollo.onnx`)**:
  ```bash
  python train/train_apollo.py --dataset-dir /path/to/music_44k --epochs 25 --batch-size 4 --export-onnx models/apollo.onnx
  ```

## 3. Áp dụng vào tool

1. Sao lưu file `.onnx` cũ trong `models/` (ví dụ đổi tên thành `apbwe.onnx.bak`).
2. Chép file `.onnx` mới export vào đúng vị trí:
   - `models/apbwe.onnx`
   - `models/novasr.onnx`
   - `models/apollo.onnx`
3. Mở tool chạy thử `auto` hoặc preset tương ứng và kiểm tra lại trên `hires-audio-checker` / MCP `audio-analyzer`.
