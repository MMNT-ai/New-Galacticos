Option Explicit
Dim fso, shell, scriptDir, rootDir, pyw, pyScript, cand1, cand2

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
rootDir = fso.GetParentFolderName(scriptDir)
pyScript = fso.BuildPath(scriptDir, "silent_demo_launch.py")

cand1 = fso.BuildPath(rootDir, ".venv\Scripts\pythonw.exe")
cand2 = fso.BuildPath(fso.GetParentFolderName(rootDir), "ML Project\.venv\Scripts\pythonw.exe")

If fso.FileExists(cand1) Then
    pyw = cand1
ElseIf fso.FileExists(cand2) Then
    pyw = cand2
Else
    pyw = "pythonw.exe"
End If

' 0 = completely hidden window, False = return immediately without blocking PowerPoint
shell.Run """" & pyw & """ """ & pyScript & """", 0, False
