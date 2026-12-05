# Installs (or updates) Grapher for this user, with a Start menu shortcut.
# irm https://raw.githubusercontent.com/xuefeng1331/Grapher/main/install.ps1 | iex
$ErrorActionPreference = 'Stop'
$dir = Join-Path $env:LOCALAPPDATA 'Programs\Grapher'
$exe = Join-Path $dir 'Grapher.exe'
New-Item -ItemType Directory -Force $dir | Out-Null
Write-Host 'Downloading Grapher...'
Invoke-WebRequest 'https://github.com/xuefeng1331/Grapher/releases/latest/download/Grapher.exe' -OutFile $exe -UseBasicParsing
$lnk = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath('Programs')) 'Grapher.lnk'))
$lnk.TargetPath = $exe
$lnk.Save()
Write-Host 'Installed. Open Grapher from the Start menu.'
Start-Process $exe
