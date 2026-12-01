@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Khong tim thay moi truong Python cua Giong Nha.
  exit /b 1
)
where uv >nul 2>nul
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install "rapidocr==3.9.0" onnxruntime
) else (
  uv pip install --python ".venv\Scripts\python.exe" "rapidocr==3.9.0" onnxruntime
)
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -c "from voice_studio.video_subtitles import make_reader; make_reader()"
if errorlevel 1 exit /b 1
echo OCR da san sang.
