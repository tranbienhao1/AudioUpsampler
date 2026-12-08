@echo off
chcp 65001 >nul
echo === Cai dat moi truong cho Audio Upsampler ===
py --version >nul 2>&1
if errorlevel 1 (
    echo [LOI] Chua cai Python 3.10+. Tai tai https://www.python.org/downloads/
    pause
    exit /b 1
)
echo [1/3] Cai dat thu vien Python (numpy, onnxruntime-directml)...
py -m pip install --upgrade pip
py -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo [LOI] Cai thu vien Python that bai.
    pause
    exit /b 1
)
echo [2/3] Kiem tra FFmpeg...
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo Khong tim thay FFmpeg trong PATH. Dang thu cai qua winget...
    winget install -e --id Gyan.FFmpeg
    echo Hay mo lai terminal/may sau khi cai FFmpeg xong.
) else (
    echo FFmpeg OK.
)
echo [3/3] Kiem tra thu muc models...
if not exist "%~dp0models\Kim_Vocal_2.onnx" (
    echo [LUU Y] Chua thay model AI trong thu muc models\.
    echo Hay tai file models.zip o muc GitHub Releases va giai nen vao thu muc models\.
) else (
    echo Models AI OK.
)
echo === Hoan tat! Nhan dup upsample.bat de chay. ===
pause
