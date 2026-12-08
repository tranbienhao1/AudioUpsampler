# Audio Upsampler & AI Denoise / Stem / Super-Resolution

Công cụ Windows xử lý, khử nhiễu đa tầng, tách AI Vocal/Beat/4-Stem, phục chế 48 kHz (DeepFilterNet3), tái tạo dải tần cao (FlashSR) và chuyển đổi âm thanh sang FLAC/M4A/Opus chất lượng cao bằng **Python 3.10+**, **FFmpeg**, và **ONNX Runtime DirectML (GPU Windows)**.

## Tính năng chính

- **Tăng tốc GPU Windows (`DmlExecutionProvider`)**: Tự động dùng GPU (Intel Iris Xe / AMD / NVIDIA) cho `Kim_Vocal_2`, `Reverb_HQ_By_FoxJoy`, `HTDemucs v4`, `FlashSR`, và `DeepFilterNet3` với fallback an toàn về CPU.
- **Khử vang phòng AI (`dereverb`) & DeepFilterNet3 AI 48 kHz (`restore_pro`)**: Xóa tiếng vang phòng bằng `Reverb_HQ_By_FoxJoy` kết hợp `DeepFilterNet3 48 kHz` full-band.
- **Tách 4 lớp AI HTDemucs v4 (`stem_demucs`) & 2 lớp (`stem_pro`) + Export Stems**: Tách riêng `Vocals / Drums / Bass (Mono) / Other`, có tùy chọn `--export-stems` lưu rời từng lớp ra thư mục `*_stems`.
- **Giao diện hỗ trợ Kéo-Thả (Drag & Drop)** trực tiếp tệp hoặc thư mục từ Windows Explorer, giữ cấu trúc thư mục con và Resume khi xử lý hàng loạt.
- **Tự động nhận diện cắt phổ & khử nhiễu 4 mức (`auto`)**: Tự phân loại `light`/`medium`/`heavy`/`extreme`, tự bù dải cao `FlashSR`/`AirExt (16–21.5 kHz)`, sửa pha & `acrossover` đồng pha.
- **4x-Oversampled True Peak Limiter (`<= -1.2 dBTP`) + Anti-Pop**: Triệt tiêu đỉnh nội suy giữa các mẫu và tiếng bụp đầu/cuối bài.
- **4 định dạng đầu ra (`--format`)**: `flac16` (mặc định), `flac24`, `m4a` (AAC 256k), `opus` (192k VBR).

## Cài đặt (3 bước)

1. Tải bản đóng gói sẵn **`AudioUpsampler_Share.zip`** (67 MB, gọn nhẹ) hoặc **`AudioUpsampler_Pro_Full.zip`** (207 MB, kèm thêm tách 4 lớp Demucs v4) tại mục **[Releases](https://github.com/tranbienhao1/AudioUpsampler/releases)** và giải nén vào một thư mục bất kỳ.
2. Nhấp đúp `setup.bat` (1 lần duy nhất) để cài `numpy`, `onnxruntime-directml` và kiểm tra/cài `FFmpeg` qua `winget` (yêu cầu máy đã có Python 3.10+).
3. Nhấp đúp `upsample.bat` để mở giao diện (hoặc chạy bằng dòng lệnh bên dưới).

## Ví dụ dòng lệnh (CLI)

```bat
upsample.bat "C:\Music\song.mp3" --clean auto
upsample.bat "C:\Music\vocal_song.mp3" --clean stem_pro --export-stems --format flac24
upsample.bat "C:\Music\complex_mix.mp3" --clean stem_demucs --format flac24
upsample.bat "C:\Music\live_reverb.mp3" --clean dereverb
upsample.bat "C:\Music\noisy_rec.mp3" --clean restore_pro
```
