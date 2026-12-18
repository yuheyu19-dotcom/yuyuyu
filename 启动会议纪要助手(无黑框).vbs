Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
projDir = fso.GetParentFolderName(WScript.ScriptFullName)
pyw = projDir & "\.venv\Scripts\pythonw.exe"
runPy = projDir & "\run.py"
WshShell.CurrentDirectory = projDir
WshShell.Run """" & pyw & """ """ & runPy & """", 0, False
