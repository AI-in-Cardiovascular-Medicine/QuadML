# Build QuadML Windows folder (PyInstaller) + Inno Setup installer.
# Requires: Python venv with requirements.txt installed, Inno Setup 6+.
#
# Usage (PowerShell, repo root or this folder):
#   .\.venv\Scripts\Activate.ps1
#   cd src
#   .\build_windows.ps1
#
# Optional:
#   .\build_windows.ps1 -SkipInstaller   # folder build only
#   .\build_windows.ps1 -CreateZip       # also write portable ZIP
#   $env:QUADML_VERSION = '1.1.0'         # installer version (default: .iss)
#   $env:QUADML_COMPRESSION = 'lzma2/normal'  # faster, larger Setup.exe
#
# Output (default):
#   QuadML_Installation_file\dist\QuadML\QuadML.exe
#   QuadML_Installation_file\installer\QuadML_Setup_1.0.exe
[CmdletBinding()]
param(
    [switch]$SkipInstaller,
    [switch]$CreateZip
)

$env:NUMEXPR_MAX_THREADS = "24"
$ErrorActionPreference = 'Stop'
$codeDir = $PSScriptRoot
$repoRoot = (Resolve-Path (Join-Path $codeDir '..')).Path
$releaseRoot = 'QuadML_Installation_file'
$spec = Join-Path $codeDir 'QuadML.spec'
$python = Get-Command python -ErrorAction Stop

Write-Host "Repo:        $repoRoot"
Write-Host "Code:        $codeDir"
Write-Host "Python:      $($python.Source)"
Write-Host "Release dir: $releaseRoot"
Write-Host ""

Set-Location $codeDir

# PyQt5 bundles an old MSVC runtime (14.26) that crashes newer native extensions
# (cvxpy solvers etc.) with 0xC0000005. Remove it so the current system runtime is used.
$qtbin = & $python.Source -c "import importlib.util, os; s = importlib.util.find_spec('PyQt5'); print(os.path.join(s.submodule_search_locations[0], 'Qt5', 'bin') if s else '')"
if ($qtbin -and (Test-Path $qtbin)) {
    Get-ChildItem $qtbin -Filter *.dll |
        Where-Object Name -match '^(msvcp140.*|vcruntime140.*|concrt140)\.dll$' |
        Remove-Item -Verbose
}

Write-Host "=== 1/4  verify_quadml_bundle.py ==="
& $python.Source -u -X faulthandler (Join-Path $codeDir 'verify_quadml_bundle.py')
if ($LASTEXITCODE -ne 0) {
    Write-Error "Bundle checks failed. Fix missing packages/files before freezing."
}

Write-Host ""
Write-Host "=== 2/4  build_quadml_icon.py ==="
& $python.Source (Join-Path $codeDir 'build_quadml_icon.py')
if ($LASTEXITCODE -ne 0) {
    Write-Error "Icon build failed."
}

New-Item -ItemType Directory -Force -Path $releaseRoot | Out-Null

Write-Host ""
Write-Host "=== 3/4  PyInstaller QuadML.spec (this can take a long time) ==="
& $python.Source -m PyInstaller $spec --noconfirm `
    --distpath (Join-Path $releaseRoot 'dist') `
    --workpath (Join-Path $releaseRoot 'build')
if ($LASTEXITCODE -ne 0) {
    Write-Error "PyInstaller failed (exit $LASTEXITCODE)."
}

$distExe = Join-Path $releaseRoot 'dist\QuadML\QuadML.exe'
$distWorker = Join-Path $releaseRoot 'dist\QuadML\QuadML_Worker.exe'
if (-not (Test-Path $distExe)) { Write-Error "Missing $distExe" }
if (-not (Test-Path $distWorker)) { Write-Error "Missing $distWorker" }
Write-Host "Folder build OK: $distExe"

if (-not $SkipInstaller) {
    Write-Host ""
    Write-Host "=== 4/4  Inno Setup (build_installer.ps1) ==="
    & (Join-Path $codeDir 'build_installer.ps1')
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Inno Setup compile failed. Install Inno Setup 6+ from https://jrsoftware.org/isinfo.php"
    }
} else {
    Write-Host ""
    Write-Host "=== 4/4  skipped installer (-SkipInstaller) ==="
}

if ($CreateZip) {
    Write-Host ""
    Write-Host "=== portable ZIP ==="
    & (Join-Path $codeDir 'create_portable_zip.ps1')
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Portable ZIP failed."
    }
}

Write-Host ""
Write-Host "Done. Keep QuadML.exe, QuadML_Worker.exe, and _internal together."
