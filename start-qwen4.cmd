@echo off
cd /d "E:\ANTIBIOTIC\basalt-rtx40\basalt-rtx40-v0.3.20-windows-x64"
"bin\basalt.exe" serve "E:\ANTIBIOTIC\Qwen4-35B-A3B-Uncensored-STQ-2.750bpw-12GB.basalt" --python ".venv\Scripts\python.exe" --max-context 65536 --kv int8 --ple-io direct --vision dynamic --max-running 1 --idle-unload 180 --fit-max-tokens --lazy
pause
