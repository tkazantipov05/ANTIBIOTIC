$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$client=New-Object Net.Sockets.TcpClient
try { $client.Connect('127.0.0.1',8080); return } catch [Net.Sockets.SocketException] {} finally { $client.Dispose() }
Set-Location (Join-Path $root 'basalt-rtx40\basalt-rtx40-v0.3.20-windows-x64')
& '.\bin\basalt.exe' serve (Join-Path $root 'Qwen4-35B-A3B-Uncensored-STQ-2.750bpw-12GB.basalt') --python '.venv\Scripts\python.exe' --max-context 65536 --kv int8 --ple-io direct --vision dynamic --max-running 1 --idle-unload 180 --fit-max-tokens --lazy
exit $LASTEXITCODE
