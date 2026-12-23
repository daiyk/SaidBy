@echo off
REM Set up a development copy. People who use an installer do not need this.

where uv >nul 2>nul
if %errorlevel% neq 0 (
    echo uv is needed to install the project. Get it with:
    echo   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
    exit /b 1
)

REM Creates .venv and installs everything, FFmpeg included (inside PyAV).
REM Add --extra cuda for the NVIDIA build of torch (about 2.6 GB).
uv sync --group dev
if errorlevel 1 exit /b 1

echo.
echo Done. Start the app with:
echo   uv run speech-app
echo.
echo Or use the command line:
echo   uv run speech-pipeline models
echo   uv run speech-pipeline setup
