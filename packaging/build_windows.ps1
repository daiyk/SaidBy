# Build the Windows app and its installer.
#
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1          # CPU build
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1 -Cuda    # NVIDIA build
#
# Needs uv (https://docs.astral.sh/uv/) and Inno Setup 6 (https://jrsoftware.org/isinfo.php).
# Result: dist\Speech-Speaker-Recognition-<version>-windows[-nvidia]-setup.exe
param([switch]$Cuda)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

# PyInstaller imports the libraries while it inspects them. Keep them from
# reporting usage or going online from the build machine.
$env:PYANNOTE_METRICS_ENABLED = "false"
$env:ORT_DISABLE_TELEMETRY = "1"
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"

if ($Cuda) {
    # torch with CUDA 12 is about 2.6 GB, so it is a separate, larger installer.
    uv sync --group packaging --extra cuda
    $flavour = "-nvidia"
} else {
    uv sync --group packaging
    $flavour = ""
}
uv run python packaging/make_icon.py
uv run python packaging/collect_licenses.py
uv run python packaging/bundle_models.py
if ($LASTEXITCODE -ne 0) { throw "The models to bundle are not complete" }
uv run pyinstaller packaging/speech_app.spec --noconfirm

$version = uv run python -c "import speech_pipeline; print(speech_pipeline.__version__)"
$iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) { throw "Inno Setup 6 was not found at $iscc" }
& $iscc "/DAppVersion=$version" "/DFlavour=$flavour" packaging\installer.iss
Write-Host "Built dist\Speech-Speaker-Recognition-$version-windows$flavour-setup.exe"
