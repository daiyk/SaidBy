; Inno Setup script for the Windows installer. Run through build_windows.ps1.
; It installs per user, so no administrator rights are needed.

#ifndef AppVersion
  #error Pass the version with /DAppVersion=1.2.3
#endif
#define AppName "SaidBy"
#define AppMutexName "SpeechSpeakerRecognition"
; The app's earlier name. An update removes its program file and shortcuts, below.
#define OldName "Speech Speaker Recognition"

[Setup]
AppId={{6C1B7B0C-6E0B-4B0A-9E55-5A7C2B9A4D11}
AppName={#AppName}
AppVersion={#AppVersion}
; The updater compares the file version of the signed installer with its own.
VersionInfoVersion={#AppVersion}
; Held by the running app (speech_app/__main__.py): it has to be closed first.
AppMutex={#AppMutexName}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
UsePreviousGroup=no
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=SaidBy-{#AppVersion}-windows-setup
SetupIconFile=..\build\icon.ico
UninstallDisplayIcon={app}\{#AppName}.exe
Compression=lzma2
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[InstallDelete]
; An update must not leave libraries of the previous version behind. The user's
; files are elsewhere, in %LOCALAPPDATA%\SpeechSpeakerRecognition.
Type: filesandordirs; Name: "{app}\_internal"
Type: files; Name: "{app}\{#OldName}.exe"
Type: filesandordirs; Name: "{autoprograms}\{#OldName}"
Type: files; Name: "{autodesktop}\{#OldName}.lnk"

[Files]
Source: "..\dist\{#AppName}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppName}.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppName}.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppName}.exe"; Description: "Open {#AppName}"; Flags: nowait postinstall skipifsilent; Check: not IsUpdate
Filename: "{app}\{#AppName}.exe"; Flags: nowait runasoriginaluser; Check: IsUpdate

[Code]
function IsUpdate: Boolean;
begin
  Result := ExpandConstant('{param:UPDATE|0}') = '1';
end;

function InitializeSetup: Boolean;
var
  Attempt: Integer;
begin
  Result := True;
  if IsUpdate then
  begin
    { The old app has just started Setup and is exiting. Give it 30 seconds.
      If another copy stays open, the normal AppMutex check still runs. }
    for Attempt := 1 to 300 do
    begin
      if not CheckForMutexes('{#AppMutexName}') then
        Break;
      Sleep(100);
    end;
  end;
end;
