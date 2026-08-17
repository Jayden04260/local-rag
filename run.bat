@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found - creating one and installing dependencies...
    echo llama-cpp-python may compile from source on first install - this can take 10-15 minutes.
    python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
)

if not exist "models\model.gguf" (
    echo.
    echo No model found at models\model.gguf - see README "Setup" for the download link.
    echo You can still index documents, but asking a question will fail until a model is downloaded.
    echo.
)

if "%~1"=="" (
    ".venv\Scripts\python.exe" run.py
) else (
    ".venv\Scripts\python.exe" run.py %*
)

echo.
pause
