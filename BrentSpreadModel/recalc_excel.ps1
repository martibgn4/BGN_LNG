# Recalculate and save a workbook in a private, hidden Excel instance (never touches the user's open Excel).
# The Bloomberg add-in can keep the hidden instance from closing (pending BDP requests), so the file is
# patched as soon as Excel has saved it, and the instance is force-stopped by its own PID if Quit stalls.
param([Parameter(Mandatory = $true)][string]$Path)
$full = (Resolve-Path $Path).Path
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class Win32 { [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid); }
"@
function Log($m) { Write-Output ("[{0:HH:mm:ss}] {1}" -f (Get-Date), $m) }

$xl = New-Object -ComObject Excel.Application
$xlPid = 0
[void][Win32]::GetWindowThreadProcessId([IntPtr]$xl.Hwnd, [ref]$xlPid)
$tmp = Join-Path ([IO.Path]::GetDirectoryName($full)) ("~recalc_" + [IO.Path]::GetFileName($full))
try {
    $xl.Visible = $false
    $xl.DisplayAlerts = $false
    $xl.AskToUpdateLinks = $false
    $wb = $xl.Workbooks.Open($full, 0, $false)
    Log "opened (Excel PID $xlPid)"
    $xl.CalculateFull()
    Log "calculated"
    # SaveCopyAs writes a complete file without waiting on the workbook's close.
    $wb.SaveCopyAs($tmp)
    Log "saved"
}
finally {
    $job = Start-Job -ScriptBlock { param($p) Start-Sleep 15; Stop-Process -Id $p -Force -ErrorAction SilentlyContinue } -ArgumentList $xlPid
    try { $wb.Close($false); $xl.Quit() } catch { }
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($xl)
    Wait-Job $job -Timeout 20 | Out-Null
    Stop-Process -Id $xlPid -Force -ErrorAction SilentlyContinue
    Remove-Job $job -Force
    Log "Excel closed"
}
if (-not (Test-Path $tmp)) { throw "Excel did not save the recalculated copy" }
Move-Item -Force $tmp $full

# Excel drops fullCalcOnLoad on save: put it back so live BDP formulas recalc when the user opens the file.
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open($full, 'Update')
try {
    $e = $zip.GetEntry('xl/workbook.xml')
    $sr = New-Object System.IO.StreamReader($e.Open())
    $xml = $sr.ReadToEnd(); $sr.Close()
    if ($xml -notmatch '<calcPr[^>]*fullCalcOnLoad') {
        if ($xml -match '<calcPr') { $xml = $xml -replace '<calcPr', '<calcPr fullCalcOnLoad="1"' }
        else { $xml = $xml -replace '</workbook>', '<calcPr fullCalcOnLoad="1"/></workbook>' }
    }
    $e.Delete()
    $n = $zip.CreateEntry('xl/workbook.xml')
    $sw = New-Object System.IO.StreamWriter($n.Open(), (New-Object System.Text.UTF8Encoding($false)))
    $sw.Write($xml); $sw.Close()
}
finally { $zip.Dispose() }
Log "fullCalcOnLoad set"
