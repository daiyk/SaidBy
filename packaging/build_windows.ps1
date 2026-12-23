# Build the Windows app and its installer.
#
#   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
#
# Needs uv (https://docs.astral.sh/uv/), Inno Setup 6 (https://jrsoftware.org/isinfo.php)
# and the speaker model in packaging\bundled_models (see packaging\README.md).
# Set SPARKLE_PUBLIC_KEY to include in-app updates signed with that key.
# Result: dist\SaidBy-<version>-windows-setup.exe
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

# PyInstaller imports the libraries while it inspects them. Keep them from
# reporting usage or going online from the build machine.
$env:PYANNOTE_METRICS_ENABLED = "false"
$env:ORT_DISABLE_TELEMETRY = "1"
$env:OPENVINO_TELEMETRY_OPTOUT = "1"
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"

# PowerShell does not stop by itself when a program reports a failure.
function Invoke-Step([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed ($LASTEXITCODE): $Program $Arguments" }
}

# Look for it first: everything before it takes ten minutes.
$iscc = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 was not found. Get it from https://jrsoftware.org/isinfo.php" }

# The packaging group always brings the processor-only torch (see pyproject.toml).
# The app downloads the NVIDIA build itself when someone wants it.
Invoke-Step uv @("sync", "--group", "packaging")
Invoke-Step uv @("run", "python", "packaging/winsparkle.py")
Invoke-Step uv @("run", "python", "packaging/make_icon.py")
Invoke-Step uv @("run", "python", "packaging/collect_licenses.py")
Invoke-Step uv @("run", "python", "packaging/bundle_models.py", "--require-speaker-model")
Invoke-Step uv @("run", "python", "packaging/nvidia_addon.py")
Invoke-Step uv @("run", "pyinstaller", "packaging/speech_app.spec", "--noconfirm")

$version = uv run python packaging/release.py --version
if ($LASTEXITCODE -ne 0) { throw "Could not read the version" }
Invoke-Step $iscc @("/Qp", "/DAppVersion=$version", "packaging\installer.iss")
Write-Host "Built dist\SaidBy-$version-windows-setup.exe"
