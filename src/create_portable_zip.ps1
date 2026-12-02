# Create a portable ZIP of dist\QuadML (no installer required).
# Use when Inno Setup is not available, or for USB / manual distribution.
# Source: src\QuadML_Installation_file\dist\QuadML (same as the Inno installer).
# Rebuild that folder with the current QuadML.spec first so Classification /
# Regression / Clustering / Survival SEARCH changes and main_window/Shared
# (live Progress/Results, target-column handling, Clustering Genie/diagnostics/
# pipeline cache, Survival compare charts, imputation / FS / SHAP split cache,
# Failed_Combinations helpers, flexible layouts, Data Description export,
# matplotlib Qt5Agg startup-flash fixes, Interpretability external hold-out /
# SHAP φ-vs-feature plots, Survival RSF/EST large-pkl limits, Stop
# Procedure .pipeline_cache cleanup, search/worker Agg flash fixes, BMP
# QuadML.ico (same letterboxed logo for desktop + taskbar), native SurvSHAP(t)
# (survshap_explainer + frozen loky → QuadML.exe via quadml_entry), SEARCH_*
# slim IPC hang fix, BorutaSelector/boruta, Random Search scipy.stats
# distributions, and multiclass/Survival Compare UX) are included.
$ErrorActionPreference = 'Stop'
$releaseRoot = Join-Path $PSScriptRoot 'QuadML_Installation_file'
$src = Join-Path $releaseRoot 'dist\QuadML'
$outDir = Join-Path $releaseRoot 'installer'
$stamp = Get-Date -Format 'yyyyMMdd'
$zipPath = Join-Path $outDir "QuadML_Portable_$stamp.zip"

if (-not (Test-Path (Join-Path $src 'QuadML.exe'))) {
    Write-Error "Missing $src\QuadML.exe — run build_windows.ps1 first."
}
if (-not (Test-Path (Join-Path $src 'QuadML_Worker.exe'))) {
    Write-Error "Missing $src\QuadML_Worker.exe — rebuild with current QuadML.spec (P3 loky fallback)."
}
$siblingIcon = Join-Path $src 'QuadML.ico'
$internalIcon = Join-Path $src '_internal\assets\QuadML.ico'
if (-not (Test-Path $siblingIcon)) {
    if (Test-Path $internalIcon) {
        Copy-Item -Force $internalIcon $siblingIcon
        Write-Host "Synced sibling desktop icon → $siblingIcon"
    } else {
        Write-Warning "Missing desktop icon: $siblingIcon (run build_quadml_icon.py from QuadML.png)"
    }
}

New-Item -ItemType Directory -Force -Path $outDir | Out-Null
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }

$sizeGb = (Get-ChildItem $src -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1GB
Write-Host "Packing $([math]::Round($sizeGb, 2)) GB — this may take several minutes..."

# tar handles large PyInstaller trees more reliably than Compress-Archive (fewer file-lock errors).
$tar = Get-Command tar -ErrorAction SilentlyContinue
if (-not $tar) {
    Write-Error 'tar.exe not found. Use Windows 10+ or install 7-Zip and zip dist\QuadML manually.'
}

& tar -acf $zipPath -C (Join-Path $releaseRoot 'dist') QuadML
if ($LASTEXITCODE -ne 0) {
    Write-Error "tar failed (exit $LASTEXITCODE). Close QuadML.exe and retry."
}

Write-Host "Created: $zipPath ($([math]::Round((Get-Item $zipPath).Length / 1GB, 2)) GB compressed)"
Write-Host "Extract anywhere and run QuadML.exe (keep _internal next to the exe)."
