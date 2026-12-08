# Audio Upsampler & AI Denoise / Stem / Super-Resolution

Công cụ Windows xử lý, khử nhiễu đa tầng, tách AI Vocal/Beat/4-Stem, phục chế 48 kHz (DeepFilterNet3), tái tạo dải tần cao (NovaSR & FlashSR) và chuyển đổi âm thanh sang FLAC/M4A/Opus chất lượng cao bằng **Python 3.10+**, **FFmpeg**, và **ONNX Runtime DirectML (GPU Windows)**.

## Tính năng chính (v1.3.0)

- **Tự động Nhạc tính & Độ ấm Analog (`auto` + `ai_musical.py`)**: Tự động phân tích độ rộng stereo (`side_mid_db`), độ động (`PLR`) và thời lượng để áp **Stem-Aware Analog Warmth & Studio Plate/Room IR** cho bài lẻ `<= 15 phút` và **Streaming Room IR + Analog Warmth** cho DJ set dài `> 15 phút`, kết hợp tái tạo cao tần `NovaSR` lên tới `22+ kHz` hoàn toàn tự động.

- **AI Master Toàn Diện (`master_ai`) & Tách AI Kép Ensemble (`stem_hq`)**: Kết hợp song song `Kim_Vocal_2` + `UVR-MDX-NET-Voc_FT`, khử vang nhẹ (`Reverb_HQ_By_FoxJoy`), lọc sạch Vocal bằng `DeepFilterNet3 48 kHz`, gom `MonoBass < 120 Hz` cho Beat, và tái tạo dải cao `15.5–23 kHz` bằng `NovaSR`.
- **AI Siêu phân giải Siêu tốc `NovaSR` (`ai_novasr` & tự động trong `auto`)**: Tốc độ ~`10x realtime` trên GPU DirectML cho cả bài lẻ lẫn DJ set dài trên 1 tiếng, ghép dải `15–23 kHz` bằng lọc FIR tuyến tính pha + 64-bit EQ cắt kim sóng mang `16 kHz` và ghi WAV streaming không giới hạn dung lượng.
- **AI Siêu nét (`--ai-shifts 2` / Checkbox GUI)**: Hỗ trợ 2 lượt dịch pha (Shift-Equivariance) khử vết nối chunk trên `master_ai`, `stem_hq`, `stem_pro`, `stem_demucs`, `dereverb`, và `restore_pro`.
- **Tăng tốc GPU Windows (`DmlExecutionProvider`) & Quản lý VRAM thông minh**: Tự động dùng GPU (Intel Iris Xe / AMD / NVIDIA) với `ORT_ENABLE_ALL`, tự động giải phóng VRAM giữa các model, và hiển thị trạng thái phần cứng trực tiếp trên giao diện.
- **Bảo toàn động lực Audiophile (`PLR >= 14 dB`) & Hi-Res 48 / 88.2 / 96 / 176.4 / 192 kHz**: Nhận diện chính xác Hi-Res tự nhiên (chỉ kích bù dải cao với bản nén cắt gãy `cliff >= 18 dB`), `4x-Oversampled True Peak Limiter (<= -1.2 dBTP)` + Anti-Pop fade.
- **Tách 4 lớp AI HTDemucs v4 (`stem_demucs`) + Export Stems**: Tách riêng `Vocals / Drums / Bass (Mono) / Other`, có `--export-stems` lưu rời từng lớp ra thư mục `*_stems`.
- **Giao diện hỗ trợ Kéo-Thả (Drag & Drop)** trực tiếp tệp/thư mục từ Windows Explorer, giữ cấu trúc thư mục con và Resume khi xử lý hàng loạt.

## Cài đặt (3 bước)

1. Tải bản đóng gói sẵn **`AudioUpsampler_Share.zip`** (gọn nhẹ, kèm `NovaSR` + `FlashSR` + `KimVocal2` + `DFNet3`) hoặc **`AudioUpsampler_Pro_Full.zip`** (đầy đủ 8 mô hình AI, kèm thêm `UVR-MDX-NET-Voc_FT`, `Reverb_HQ_By_FoxJoy`, `HTDemucs v4`) tại mục **[Releases](https://github.com/tranbienhao1/AudioUpsampler/releases)** và giải nén vào một thư mục bất kỳ.
2. Nhấp đúp `setup.bat` (1 lần duy nhất) để cài `numpy`, `onnxruntime-directml` và kiểm tra/cài `FFmpeg` qua `winget` (yêu cầu máy đã có Python 3.10+).
3. Nhấp đúp `upsample.bat` để mở giao diện (hoặc chạy bằng dòng lệnh bên dưới).

## Ví dụ dòng lệnh (CLI)

```bat
upsample.bat "C:\Music\song.mp3" --clean auto
upsample.bat "C:\Music\song.mp3" --clean master_ai --export-stems --format flac24
upsample.bat "C:\Music\vocal_song.mp3" --clean stem_hq --ai-shifts 2 --export-stems --format flac24
upsample.bat "C:\Music\dj_set.mp3" --clean ai_novasr --format flac24
upsample.bat "C:\Music\complex_mix.mp3" --clean stem_demucs --format flac24
upsample.bat "C:\Music\live_reverb.mp3" --clean dereverb
upsample.bat "C:\Music\noisy_rec.mp3" --clean restore_pro
```
