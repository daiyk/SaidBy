; Inno Setup script for the Windows installer. Run through build_windows.ps1.
; It installs per user, so no administrator rights are needed.

#ifndef AppVersion
  #define AppVersion "0.2.0"
#endif
#ifndef Flavour
  #define Flavour ""
#endif
#define AppName "Speech Speaker Recognition"

[Setup]
AppId={{6C1B7B0C-6E0B-4B0A-9E55-5A7C2B9A4D11}
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=Speech-Speaker-Recognition-{#AppVersion}-windows{#Flavour}-setup
SetupIconFile=..\build\icon.ico
UninstallDisplayIcon={app}\{#AppName}.exe
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "..\dist\{#AppName}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppName}.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppName}.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppName}.exe"; Description: "Open {#AppName}"; Flags: nowait postinstall skipifsilent
