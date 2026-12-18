# 一键在 Windows 桌面创建「本地会议纪要助手」快捷方式
$projDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$pyw = Join-Path $projDir ".venv\Scripts\pythonw.exe"
$runPy = Join-Path $projDir "run.py"
$ico = Join-Path $projDir "assets\app_icon.ico"
$desktop = [Environment]::GetFolderPath("Desktop")
$programs = [Environment]::GetFolderPath("Programs")

$shell = New-Object -ComObject WScript.Shell
foreach ($dir in @($desktop, $programs)) {
    $lnkPath = Join-Path $dir "本地会议纪要助手.lnk"
    $shortcut = $shell.CreateShortcut($lnkPath)
    $shortcut.TargetPath = $pyw
    $shortcut.Arguments = "`"$runPy`""
    $shortcut.WorkingDirectory = $projDir
    if (Test-Path $ico) { $shortcut.IconLocation = "$ico,0" }
    $shortcut.Description = "100% 本地离线录音、说话人分离与会议纪要助手"
    $shortcut.Save()
    Write-Host "已创建快捷方式：$lnkPath" -ForegroundColor Green
}
