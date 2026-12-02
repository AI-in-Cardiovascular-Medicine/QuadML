# Build QuadML_Setup.exe with Inno Setup (Phase 6)
# Prefer src\build_windows.ps1 which runs verify + icon + PyInstaller first.
# This script only compiles the installer from an existing folder build.
$ErrorActionPreference = 'Stop'
$codeDir = $PSScriptRoot
$releaseRoot = 'QuadML_Installation_file'
$distDir = Join-Path $releaseRoot 'dist\QuadML'
$distExe = Join-Path $distDir 'QuadML.exe'
$distWorker = Join-Path $distDir 'QuadML_Worker.exe'
$issFile = Join-Path $codeDir 'QuadML_installer.iss'
$outDir = Join-Path $releaseRoot 'installer'
$iconIco = Join-Path $codeDir '..\assets\QuadML.ico'
$distIcon = Join-Path $distDir 'QuadML.ico'

if (-not (Test-Path $distExe)) {
    Write-Error "Missing build output: $distExe`nRun pyinstaller into QuadML_Installation_file first."
}
if (-not (Test-Path $distWorker)) {
    Write-Error "Missing worker EXE: $distWorker`nRebuild with current QuadML.spec (P3 loky fallback sibling required)."
}


$isccCandidates = @(
    (Join-Path $releaseRoot 'tools\InnoSetup6\ISCC.exe')
    (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 7\ISCC.exe')
    (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe')
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 7\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 7\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 5\ISCC.exe"
)
$iscc = $isccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $iscc) {
    Write-Host "Inno Setup compiler (ISCC.exe) was not found."
    Write-Host ""
    Write-Host "Install Inno Setup 6 from: https://jrsoftware.org/isinfo.php"
    Write-Host "Or: winget install JRSoftware.InnoSetup"
    Write-Host "Then re-run:  .\build_installer.ps1"
    Write-Host ""
    Write-Host "Or open QuadML_installer.iss in Inno Setup Compiler and click Compile."
    exit 1
}

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$distSizeGb = (Get-ChildItem $distDir -Recurse -File |
    Measure-Object -Property Length -Sum).Sum / 1GB
Write-Host "Source bundle: $([math]::Round($distSizeGb, 2)) GB (compression may take 20-60+ minutes)"
Write-Host "Using: $iscc"
Write-Host "Compiling $issFile ..."
Write-Host "Output folder: $outDir"

# Optional overrides of the .iss defaults (used by the GitHub Actions build).
$isccArgs = @()
if ($env:QUADML_VERSION) { $isccArgs += "/DMyAppVersion=$env:QUADML_VERSION" }
if ($env:QUADML_COMPRESSION) { $isccArgs += "/DMyCompression=$env:QUADML_COMPRESSION" }

& $iscc @isccArgs $issFile
if ($LASTEXITCODE -ne 0) {
    Write-Error "Installer compile failed (exit $LASTEXITCODE)"
}

$setup = Get-ChildItem $outDir -Filter 'QuadML_Setup_*.exe' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($setup) {
    $sizeGb = [math]::Round($setup.Length / 1GB, 2)
    Write-Host ""
    Write-Host "SUCCESS: $($setup.FullName) ($sizeGb GB)"
} else {
    Write-Warning "Compile finished but no QuadML_Setup_*.exe found in $outDir"
}
