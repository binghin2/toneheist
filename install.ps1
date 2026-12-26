# ToneHeist installer for Windows. Run it again to update.
#   irm https://raw.githubusercontent.com/binghin2/toneheist/main/install.ps1 | iex
& {
    $ErrorActionPreference = "Stop"

    function Update-Path {
        $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                    [Environment]::GetEnvironmentVariable("Path", "User")
    }

    foreach ($tool in @(@("uv", "astral-sh.uv"), @("ffmpeg", "Gyan.FFmpeg"))) {
        if (Get-Command $tool[0] -ErrorAction SilentlyContinue) { continue }
        if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
            throw "winget is missing. Install 'App Installer' from the Microsoft Store, then run this again."
        }
        Write-Host "Installing $($tool[0])..."
        winget install -e --id $tool[1] --source winget --accept-package-agreements --accept-source-agreements
        Update-Path
        if (-not (Get-Command $tool[0] -ErrorAction SilentlyContinue)) {
            throw "$($tool[0]) was not found after installing it. Open a new PowerShell window and run this again."
        }
    }

    Write-Host "Installing ToneHeist. This downloads several GB..."
    uv tool install --managed-python --python 3.12 --torch-backend=auto --reinstall-package toneheist "toneheist[youtube] @ https://github.com/binghin2/toneheist/archive/refs/heads/main.zip"
    if ($LASTEXITCODE -ne 0) { throw "ToneHeist could not be installed. See the message above." }
    uv tool update-shell

    $app = Join-Path (uv tool dir --bin) "toneheist-app.exe"
    $shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut(
        (Join-Path ([Environment]::GetFolderPath("Desktop")) "ToneHeist.lnk"))
    $shortcut.TargetPath = $app
    $shortcut.Save()
    Write-Host "Done. Open ToneHeist from the desktop icon. Close its window to quit." -ForegroundColor Green
}
