# Triển khai AudioUpsampler lên Modal Serverless GPU (`modal.com`)

Chạy **1 lần duy nhất** trên máy Windows (PowerShell 5.1) để đưa toàn bộ AI lên GPU đám mây Modal:
- **Máy local không load bất kỳ model AI nào vào RAM/CPU**.
- **Tự đánh thức GPU** khi bạn bấm **Bắt đầu** và **tự tắt về `0` sau 2 giây** không dùng (`scaledown_window=2`).
- **Endpoint HTTPS cố định**: nhập 1 lần vào nút **Modal GPU** (hoặc `upsample_settings.json`), dùng mãi mãi không cần mở trình duyệt.

## Cách 1: Chạy script tự động 1 lệnh (Khuyên dùng)

Mở PowerShell trong thư mục `c:\Users\thien\Downloads\Mp3ToFlac` và chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\deploy_modal.ps1
```

(Mặc định dùng GPU `L4`, hỗ trợ tới `8×L4` song song cho file dài >= 8 phút; muốn đổi sang `T4`, thêm `-GpuType T4`.)

## Cách 2: Chạy từng lệnh thủ công (Windows PowerShell 5.1 — mỗi lệnh 1 dòng)

1. Cài `modal`:
```powershell
py -m pip install -U modal
```

2. Đăng nhập Modal (chỉ làm 1 lần):
```powershell
py -m modal setup
```

3. Tạo API Key bảo mật (`X-API-Key`) trên Modal Secret (thay `YOUR_SECRET_KEY` bằng chuỗi bí mật của bạn):
```powershell
py -m modal secret create audio-upsampler-api-key "AUDIO_UPSAMPLER_API_KEY=YOUR_SECRET_KEY" --force
```

4. Tạo Modal Volume lưu trữ vĩnh viễn toàn bộ model AI và upload thư mục `models\` lên cloud (chỉ upload 1 lần):
```powershell
py -m modal volume create audio-upsampler-models
```
```powershell
py -m modal volume put audio-upsampler-models ".\models" "/" --force
```

5. Deploy endpoint ASGI cố định (chọn `T4` hoặc `L4`):
```powershell
$env:MODAL_GPU_TYPE = "L4"
```
```powershell
py -m modal deploy core/modal_server.py
```

6. Lấy link HTTPS dạng `https://<workspace>--audio-upsampler-gpu-fastapi-app.modal.run` in ra ở bước 5:
   - Trên GUI: bấm nút **Modal GPU** -> bật checkbox **Modal Serverless GPU** -> dán **Endpoint URL** + **API Key** -> bấm **Lưu**.
   - Trên CLI: `py upsample.py "song.mp3" --use-modal --clean ultra_clean --ultra-smooth`
