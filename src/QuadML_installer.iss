; Inno Setup script for QuadML Windows installer
;
; Prerequisites:
;   1. Regenerate desktop icon (from assets\QuadML.png):
;        python src\build_quadml_icon.py
;   2. Build the app into QuadML_Installation_file\dist\QuadML
;      (always rebuild from current src — SEARCH_* + main_window/Shared
;       + Clustering Genie/diagnostics/cache + Survival compare charts
;       + imputation / FS / SHAP-cache / Failed_Combinations helpers
;       + flexible layouts / Data Description / Qt5Agg startup-flash fixes
;       + Interpretability external hold-out / SHAP φ-vs-feature plots
;       + Survival RSF/EST large-pkl limits / Stop Procedure cache cleanup
;       + search/worker Agg backend / GUI reparent flash fixes
;       + BMP QuadML.ico (same letterboxed logo for desktop + taskbar)
;       + Native SurvSHAP(t) (survshap_explainer.py) + survival_interpretability
;       + Frozen SurvSHAP loky → QuadML.exe (configure_frozen_survshap_loky_executable)
;       + SEARCH_* slim IPC hang fix (no fitted pipelines/labels over loky)
;       + BorutaSelector/boruta FS + Random Search scipy.stats distributions
;       + Multiclass ROC-compare / Survival Compare checklist UX
;       + environment_manifest / quadml_logging / pipeline_serialization Shared modules
;       are packaged live via QuadML.spec)
;      Must include:
;        - QuadML.exe         (Solution O entry: quadml_entry.py)
;        - QuadML_Worker.exe  (P3 loky fallback; keep beside QuadML.exe)
;        - QuadML.ico         (sibling desktop/Start Menu icon)
;   3. Install Inno Setup 6+: https://jrsoftware.org/isinfo.php
;   4. Compile:
;        src\build_windows.ps1
;      or src\build_installer.ps1 after a PyInstaller run
;      or open this file in Inno Setup Compiler and click Compile.
;
; Desktop / Start Menu / uninstall icon: sibling QuadML.ico next to QuadML.exe
; (copied from assets\QuadML.ico, built from QuadML.png). Also embedded in
; QuadML.exe via PyInstaller. Avoid relying only on _internal\assets paths —
; Windows shortcuts resolve sibling .ico more reliably.
;
; Output: L:\QuadML_Installation_file\installer\QuadML_Setup_1.0.exe

#define MyAppName "QuadML"
; Version and compression can be overridden with ISCC /DMyAppVersion=... /DMyCompression=...
#ifndef MyAppVersion
  #define MyAppVersion "1.0"
#endif
#ifndef MyCompression
  #define MyCompression "lzma2/max"
#endif
#define MyAppPublisher "AI-CVM Lab"
#define MyAppURL "https://ai-cvm.org/"
#define MyAppExeName "QuadML.exe"
#define MyAppIconName "QuadML.ico"
#define DistDir "L:\QuadML_Installation_file\dist\QuadML"
#define OutDir "L:\QuadML_Installation_file\installer"
#define IconSource "L:\QuadML\assets\QuadML.ico"

[Setup]
AppId={{A7B3C4D5-E6F7-4890-ABCD-EF1234567890}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
OutputDir={#OutDir}
OutputBaseFilename=QuadML_Setup_{#MyAppVersion}
; Large ML bundle (~1.6 GB unpacked). Compression takes time but shrinks download size.
Compression={#MyCompression}
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\{#MyAppIconName}
SetupIconFile={#IconSource}
LicenseFile=
InfoBeforeFile=
InfoAfterFile=

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "launchapp"; Description: "Launch QuadML after installation"; GroupDescription: "Post-install:"; Flags: unchecked

[Files]
; Entire PyInstaller folder build (QuadML.exe + QuadML_Worker.exe + _internal\).
; Solution O uses QuadML.exe with QUADML_ROLE=worker|search; Worker.exe is the
; P3 loky fallback — keep both in the install tree.
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; Explicit desktop/Start Menu icon beside the EXE (from QuadML.png → QuadML.ico).
Source: "{#IconSource}"; DestDir: "{app}"; DestName: "{#MyAppIconName}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppIconName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon; IconFilename: "{app}\{#MyAppIconName}"

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent; Tasks: launchapp

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
