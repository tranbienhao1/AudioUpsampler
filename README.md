# Audio Upsampler & AI Denoise / Stem / Super-Resolution

Công cụ Windows xử lý, khử nhiễu đa tầng, tách AI Vocal/Beat/4-Stem, phục chế 48 kHz (DeepFilterNet3), tái tạo dải tần cao (NovaSR & FlashSR) và chuyển đổi âm thanh sang FLAC/M4A/Opus chất lượng cao bằng **Python 3.10+**, **FFmpeg**, và **ONNX Runtime DirectML (GPU Windows)**.

## Tính năng chính (v1.10.0)

- **Lịch nâng cấp nối đuôi**: `--schedule` chạy lại mỗi 30 phút, `--schedule-minutes N` cho chu kỳ tùy chỉnh, lượt đầu chạy ngay, các lượt không chạy chồng và tự nối tiếp sau một lượt dài.
- **Master trong suốt & Auto Quality Guard**: `--clean transparent` chỉ sửa lỗi đo được như DC, ngược pha, ù điện, lệch kênh và clipping. Chế độ `auto` tự chọn mức `light/balanced/strong` theo chất lượng nguồn, so sánh phổ/DR14/pha trước và sau, rồi tự fallback về `transparent` khi master làm lệch nhạc quá mạnh.

- **Modal Serverless GPU (`core/modal_server.py`, `core/modal_client.py`, `MODAL_DEPLOY.md`, `v1.9.0`)**: Thay thế hoàn toàn Google Colab bằng Modal Serverless GPU (`L4` mặc định, tối đa `8×L4` song song cho bài `>= 8 phút`, `scaledown_window=2s` tự tắt về 0, timeout `3600s`, xác thực `X-API-Key`, máy local không nạp model AI vào RAM/CPU). Hỗ trợ 2 nút riêng **Bắt đầu Nội bộ** / **Bắt đầu Modal**, tự động dừng container khi bấm **Hủy**, và chạy song song tối đa 4 bài trong hàng đợi Modal.
- **Tối ưu tốc độ & chi phí Lossless 100% (`v1.9.0`)**: Rút gọn image GPU (gỡ `tensorrt-cu12`, nạp thẳng model CUDA FP16 Tensor Core cache sẵn tại `/vol/models_fp16`), truyền tổng thời lượng gốc `routing_duration_sec` để DJ set dài (`> 15 phút`) định tuyến đúng sang `NovaSR` thay vì chạy chuỗi bài ngắn, đẩy 1 bản gốc `in_full` để từng worker `L4` tự seek/cắt trên NVMe cục bộ, truyền trung gian bằng `flac24` level `0` (lossless 100%), và `order_outputs=False` cập nhật tiến độ ngay khi từng đoạn xong.

- **Kiến trúc mô-đun & Giao diện Sáng/Tối + ABX 10 lượt (`v1.8.0`)**: Tách gọn `upsample.py` thành `core/pipeline.py`, `core/audio_metrics.py`, `core/audio_qa.py`, `core/pcm_stream.py`, `ui/app.py`, `ui/theme.py` kèm bộ test tự động `tests/`. Giao diện hỗ trợ đổi nhanh **Light/Dark** (`DwmSetWindowAttribute`), bảng hàng đợi `Treeview` + **Thử lại mục lỗi**, trình nghe **A/B tức thì không khựng** qua WinMM (`core/ab_player.py`) và **ABX 10 lượt** tính `p-value`.
- **Auto-QA, ReplayGain Album, Chapter Split & MCP QA (`v1.8.0`)**: Thêm kiểm định đầu ra tự động (`--qa`), tính `REPLAYGAIN_ALBUM_GAIN/PEAK` cho batch FLAC (`--album-replaygain`), tách video YouTube theo chapter (`--split-chapters`), nút **Cập nhật yt-dlp** 1-click, và MCP server `mcp_audio_qa.py` (`audio-upsampler-qa`) để audit/benchmark đầu ra trực tiếp.
- **Tải YouTube không nén lại MP3 + Streaming PCM + Auto-Apollo (`v1.8.0`)**: `core/yt_download.py` tải thẳng stream gốc Opus/M4A (không qua bước nén lại MP3) hỗ trợ `--yt-cookies` (`chrome`/`edge`/`firefox`/`brave`), `StreamingPcmReader` giữ RAM thấp cho mixset nhiều giờ trên `NovaSR`/`AP-BWE`/`Apollo`, tự động kích hoạt `Apollo` cho file nén bitrate thấp trong `auto`/`master_ai`, `run_with_iobinding_safe` trên ONNX Runtime, và thêm định dạng xuất **ALAC** + **WAV 24-bit**.
- **Train AI Colab bền vững (`train/`, `v1.8.0`)**: Bổ sung AMP (`--amp auto`), Gradient Checkpointing (`--grad-checkpoint`), `MelPerceptualLoss`, GAN Discriminator tùy chọn (`--use-gan`), và tự động hạ micro-batch khi gặp CUDA OOM.

- **Phục hồi Nhạc Nén AI `Apollo Universal` (`ai_apollo`, `ai_apollo.py`, `models/apollo.onnx`)**: Mô hình Roformer band-sequence chuyên khôi phục nhạc nén MP3/AAC/Opus toàn dải 44.1 kHz (xuất thuần ONNX FP16-weights ~75 MB, chạy trực tiếp DirectML GPU / CPU không cần PyTorch), đồ thị mượt tự nhiên không cần ghép crossover cứng.
- **Tối ưu độ mượt phổ & chống kích hoạt nhầm trên nhạc Acoustic/Classical (`v1.7.0`)**: Chống vách cắt 20 kHz YouTube/Opus bằng crossover thích ứng `±1000 Hz`, bổ sung Peak-Hold Cap 95th percentile (`_compute_sr_match_and_slope`) và siết ngưỡng `hf_cutoff` cho nhạc piano/acoustic mộc (`7/7` thể loại đạt *No sharp cutoff* & *Clipping: none found*).
- **Tải phụ đề YouTube song song (`yt_download.py`)**: Đưa `_try_download_yt_sub` chạy nền song song trong lúc tải MP3, loại bỏ hoàn toàn đoạn dừng 10–25 giây ở mốc 95% (`Đang nhúng ảnh bìa`).

- **Tải & Upsample YouTube hàng loạt + Ảnh bìa 4K (`yt_download.py`, `--youtube`)**: Dán nhiều link YouTube / YouTube Music (hoặc nạp `.txt`), tự tải MP3 + nhúng ảnh bìa sắc nét 4K (`4096x4096`) và upsample tự động qua nút **Bắt đầu** duy nhất (hỗ trợ cả tệp cục bộ lẫn link YouTube trong 1 lần bấm), có prefetch tải trước link tiếp theo khi chạy hàng loạt.
- **Tự động tải Lyric đồng bộ LRCLIB & Đóng gói `.RAR` (`lrc_packager.py`, `--rar`)**: Tích hợp tìm lời bài hát chuẩn `lrcget` (synced `.lrc` / plain fallback) và đóng gói thành `<Tên bài> - <Ca sĩ chính>.rar` chứa thư mục cùng tên gồm file nhạc + `.lrc` + `cover.jpg` (chỉ giữ mỗi file `.rar` gọn gàng).
- **Tăng tốc AI & Pipeline (`v1.6.0`)**: Vector hóa `iSTFT`/`OLA` (MDX-Net & AP-BWE), gộp kênh stereo `batch=2` cho `AP-BWE` trên GPU DirectML, chạy nền **CPU head-start** cho `AP-BWE` trong lúc `Kim_Vocal_2` chạy trên GPU, prefetch LRCLIB song song khi mã hóa FLAC (`-compression_level 1`) và đóng gói WinRAR Store (`-m0`) giữ nguyên 100% chất lượng âm thanh.

- **`Mel-Band RoFormer` (`stem_roformer`) & `Musical 4-Stem` (`musical_4stem`) + `MatchRef` (`--reference`)**: Tách vocal chuẩn phòng thu, xử lý nhạc tính 4 lớp độc lập (HTDemucs v4), và khớp phổ EQ + không gian theo bài mẫu chuẩn (`ai_matchref.py`).
- **Mastering Thích Ứng Đa Thể Loại (`auto` v1.5.0)**: Tự nhận diện nhạc cổ điển/acoustic động lớn (`is_acoustic_dynamic`) để bảo toàn 100% độ động, tối ưu độ mở stereo/pha cho Rock/Ballad/Jazz/Hip-Hop/Bolero/Pop/EDM, tự động dò vách cắt MP3 `18–21.5 kHz` ở `48 kHz` để kích hoạt `AP-BWE`, đạt `0` clipping & True Peak `<= -1.2 dBTP`.

- **`AP-BWE 48 kHz` (`ai_apbwe` & tự động trong `auto` cho bài `<= 15 phút`)**: Tái tạo đồng thời Pha + Biên độ (`15.4–22+ kHz`) mượt không bậc thềm, kết hợp tăng chi tiết vi mô theo lớp (`Stem-Aware Micro-Detail`), độ ấm analog & không gian phòng thu (`Plate/Room IR`, `ai_musical.py`), và **Streaming Room IR + `NovaSR`** cho DJ set dài `> 15 phút`.
- **Tối ưu tốc độ đa tầng (`v1.4.0`)**: Pipeline bất đồng bộ 3 tầng (`STFT` nền + `DirectML IOBinding` + `iSTFT` nền), ghi WAV trung gian `32-bit float` trực tiếp không suy hao, giữ warm cache DirectML giữa các bài, phân tích tín hiệu song song và tối ưu `-filter_threads`.

- **AI Master Toàn Diện (`master_ai`) & Tách AI Kép Ensemble (`stem_hq`)**: Kết hợp song song `Kim_Vocal_2` + `UVR-MDX-NET-Voc_FT`, khử vang nhẹ (`Reverb_HQ_By_FoxJoy`), lọc sạch Vocal bằng `DeepFilterNet3 48 kHz`, gom `MonoBass < 120 Hz` cho Beat, và tái tạo dải cao `15.5–23 kHz` bằng `NovaSR`.
- **AI Siêu phân giải Siêu tốc `NovaSR` (`ai_novasr` & tự động trong `auto`)**: Tốc độ ~`10x realtime` trên GPU DirectML cho cả bài lẻ lẫn DJ set dài trên 1 tiếng, ghép dải `15–23 kHz` bằng lọc FIR tuyến tính pha + 64-bit EQ cắt kim sóng mang `16 kHz` và ghi WAV streaming không giới hạn dung lượng.
- **AI Siêu nét (`--ai-shifts 2` / Checkbox GUI)**: Hỗ trợ 2 lượt dịch pha (Shift-Equivariance) khử vết nối chunk trên `master_ai`, `stem_hq`, `stem_pro`, `stem_demucs`, `dereverb`, và `restore_pro`.
- **Tăng tốc GPU Windows (`DmlExecutionProvider`) & Quản lý VRAM thông minh**: Tự động dùng GPU (Intel Iris Xe / AMD / NVIDIA) với `ORT_ENABLE_ALL`, tự động giải phóng VRAM giữa các model, và hiển thị trạng thái phần cứng trực tiếp trên giao diện.
- **Bảo toàn động lực Audiophile (`PLR >= 14 dB`) & Hi-Res 48 / 88.2 / 96 / 176.4 / 192 kHz**: Nhận diện chính xác Hi-Res tự nhiên (chỉ kích bù dải cao với bản nén cắt gãy `cliff >= 18 dB`), `4x-Oversampled True Peak Limiter (<= -1.2 dBTP)` + Anti-Pop fade.
- **Tách 4 lớp AI HTDemucs v4 (`stem_demucs`) + Export Stems**: Tách riêng `Vocals / Drums / Bass (Mono) / Other`, có `--export-stems` lưu rời từng lớp ra thư mục `*_stems`.
- **Giao diện hỗ trợ Kéo-Thả (Drag & Drop)** trực tiếp tệp/thư mục từ Windows Explorer, giữ cấu trúc thư mục con và Resume khi xử lý hàng loạt.

## Cài đặt (3 bước)

1. Tải bản đóng gói sẵn **`AudioUpsampler_Share.zip`** (gọn nhẹ, kèm `NovaSR` + `FlashSR` + `KimVocal2` + `DFNet3`) hoặc **`AudioUpsampler_Pro_Full.zip`** (đầy đủ 11 mô hình AI, kèm thêm `Apollo Universal`, `AP-BWE 48 kHz`, `Mel-Band RoFormer`, `UVR-MDX-NET-Voc_FT`, `Reverb_HQ_By_FoxJoy`, `HTDemucs v4`) tại mục **[Releases](https://github.com/tranbienhao1/AudioUpsampler/releases)** và giải nén vào một thư mục bất kỳ.
2. Nhấp đúp `setup.bat` (1 lần duy nhất) để cài `numpy`, `onnxruntime-directml`, `yt-dlp` và kiểm tra/cài `FFmpeg` qua `winget` (yêu cầu máy đã có Python 3.10+).
3. Nhấp đúp `upsample.bat` để mở giao diện (hoặc chạy bằng dòng lệnh bên dưới).

## Ví dụ dòng lệnh (CLI)

```bat
upsample.bat "C:\Music\song.mp3" --clean auto
upsample.bat --youtube "https://www.youtube.com/watch?v=..." --clean auto --rar
upsample.bat "C:\Music\song.mp3" --clean musical_4stem --format flac24
upsample.bat "C:\Music\song.mp3" --clean ai_apollo --format flac24
upsample.bat --youtube "https://www.youtube.com/watch?v=..." --clean auto --rar --reference "C:\Music\ref_master.flac" --format flac24
upsample.bat "C:\Music\song.mp3" --clean ai_apbwe --format flac24
upsample.bat "C:\Music\song.mp3" --clean master_ai --export-stems --format flac24
upsample.bat "C:\Music\vocal_song.mp3" --clean stem_hq --ai-shifts 2 --export-stems --format flac24
upsample.bat "C:\Music\dj_set.mp3" --clean ai_novasr --format flac24
upsample.bat "C:\Music\complex_mix.mp3" --clean stem_demucs --format flac24
upsample.bat "C:\Music\live_reverb.mp3" --clean dereverb
upsample.bat "C:\Music\noisy_rec.mp3" --clean restore_pro
upsample.bat "C:\Music\master.wav" --clean transparent --format flac24 --qa
```

## Lịch nâng cấp tự động nối đuôi

Có thể để tool quét lại thư mục theo chu kỳ 30 phút. Lượt đầu chạy ngay, các
lượt không chạy chồng lên nhau và tệp đã có đầu ra sẽ tự được bỏ qua.

```bat
upsample.bat "C:\Music\Incoming" -o "C:\Music\Upgraded" --clean auto --format flac24 --schedule-minutes 30
```

Với đúng chu kỳ mặc định 30 phút, có thể rút gọn thành `--schedule`.

Một lượt xử lý sẽ đi hết hàng đợi hiện có. Nếu lượt đó xong sớm, các tệp còn
trong hàng đợi được làm tiếp ngay. Nếu lượt đó kéo dài quá 30 phút, lần quét
kế tiếp bắt đầu ngay sau khi lượt hiện tại hoàn tất. Dùng `--schedule-runs 4`
để giới hạn bốn lượt, hoặc nhấn `Ctrl+C` để dừng lịch chạy liên tục.

Trình chuyển đổi MP3→FLAC độc lập cũng hỗ trợ lịch và xử lý thư mục con.

```bat
python mp3_to_flac.py "C:\Music\Incoming" -o "C:\Music\FLAC" --recursive --schedule-minutes 30
```

### Đăng ký lịch chạy sau khi khởi động Windows

Có thể tạo một Windows Task Scheduler chạy lịch 30 phút. Task dùng `--resume`,
tắt đóng gói RAR và giữ logic nối đuôi của tool. Nếu một lượt kéo dài quá 30
phút, lượt tiếp theo bắt đầu ngay sau khi lượt hiện tại hoàn tất. Windows cũng
bỏ qua trigger trùng khi tiến trình lịch đang chạy.

```bat
upsample.bat "C:\Music\Incoming" -o "C:\Music\Upgraded" --clean auto --format flac24 --install-schedule
```

Task mặc định có tên `AudioUpsampler-30min`. Xem trạng thái bằng lệnh sau.

```bat
schtasks /Query /TN AudioUpsampler-30min /FO LIST
```

Xóa lịch khi không cần dùng nữa.

```bat
upsample.bat --uninstall-schedule --schedule-task-name AudioUpsampler-30min
```
