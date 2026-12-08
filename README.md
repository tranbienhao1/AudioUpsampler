# Audio Upsampler & AI Denoise / Stem / Super-Resolution

Công cụ Windows xử lý, khử nhiễu đa tầng, tách AI Vocal/Beat, tái tạo dải tần cao (FlashSR) và chuyển đổi âm thanh sang FLAC/M4A/Opus chất lượng cao bằng **Python 3.10+**, **FFmpeg**, và **ONNX Runtime DirectML (GPU Windows)**.

## Tính năng chính

- **Tăng tốc GPU Windows (`DmlExecutionProvider`)**: Tự động dùng GPU (Intel Iris Xe / AMD / NVIDIA) cho các model ONNX (`Kim_Vocal_2`, `FlashSR`, `GTCRN`) với fallback an toàn về CPU.
- **4x-Oversampled True Peak Limiter (`<= -1.0 dBTP`)**: Hạn chế đỉnh nội suy giữa các mẫu (inter-sample peaks) để tránh vỡ tiếng khi phát qua DAC.
- **Khử tiếng bụp đầu bài**: Dùng `asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.12:curve=cub` triệt xung transient tại `t=0`.
- **Khử nhiễu đa tầng**: Kết hợp `adeclick`, `afftdn`, `compand` gate mềm, `RNNoise` và EQ thích ứng 3 dải (`auto`, `stem_pro`, `hiss`, `deep`, `ai_sr`, `restore_pro`, `music`, `enhance`, `dj`, `master`, `voice`, `vinyl`).
- **4 định dạng đầu ra (`--format`)**: `flac16` (mặc định), `flac24`, `m4a` (AAC 256k), `opus` (192k VBR).

## Cài đặt (Dành cho người tải từ GitHub)

1. **Tải mã nguồn**: Clone repo hoặc chọn **Code -> Download ZIP** trên GitHub rồi giải nén.
2. **Tải model AI**: Vào mục **Releases** trên GitHub, tải `models.zip` và giải nén toàn bộ các file (`.onnx`, `.rnnn`) vào thư mục `models/`.
3. **Cài đặt tự động**: Nhấp đúp `setup.bat` để tự cài `numpy`, `onnxruntime-directml` và kiểm tra/cài `FFmpeg` (qua `winget`).
4. **Chạy chương trình**: Nhấp đúp `upsample.bat` (hoặc chạy bằng dòng lệnh bên dưới).

## Ví dụ dòng lệnh (CLI)

```bat
upsample.bat "C:\Music\song.mp3" --clean auto
upsample.bat "C:\Music\vocal_song.mp3" --clean stem_pro --format flac24
upsample.bat "C:\Music\noisy.mp3" --clean deep --normalize
upsample.bat "C:\Music\low_rate.mp3" --clean ai_sr
```
