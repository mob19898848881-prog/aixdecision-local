@echo off
REM ============================================================================
REM  aiXdecision-4B local decision service - autostart
REM
REM  Starts two processes:
REM    1) llama-server  - serves the Q4_K_M GGUF on 127.0.0.1:8081
REM    2) decision api  - the Luna Decisions interface on 127.0.0.1:8090
REM
REM  Both flags sets matter for accuracy:
REM    --override-kv qwen35.attention.causal=bool:false
REM        the full-attention layers attend over the whole prompt while the linear-attention layers stay
REM        causal, exactly as in training. Reading the prompt causally costs the model about 26 points.
REM    --parallel 1 --ctx-checkpoints 0 -ub 16384
REM        a second slot would batch another prompt into this one, and a split prompt breaks the attention.
REM        A stock server that splits the prompt costs the model about 7.7 points on DecideBench.
REM
REM  The script is idempotent: it does nothing when the service is already up.
REM ============================================================================
setlocal

set ROOT=D:\aiXdecision
set MODEL=%ROOT%\weights\gguf\aiXdecision-261115-Q4_K_M.gguf
set LLAMA_BIN=%ROOT%\tools\llamacpp-cpu
set LLAMA_PORT=8081
set DECISION_PORT=8090
set LOGDIR=%ROOT%\logs

if not exist "%MODEL%" (
  echo [SKIP] GGUF not found: %MODEL%
  exit /b 0
)
if not exist "%LLAMA_BIN%\llama-server.exe" (
  echo [SKIP] llama-server not found: %LLAMA_BIN%
  exit /b 0
)
if not exist "%LOGDIR%" mkdir "%LOGDIR%" >nul 2>&1

REM already up?  A tiny health probe is enough.
for /f "tokens=2" %%p in ('netstat -ano ^| findstr "LISTENING" ^| findstr ":%DECISION_PORT%"') do set FOUND=%%p
if defined FOUND (
  echo [SKIP] the decision service is already listening on %DECISION_PORT%
  exit /b 0
)

echo [1/2] starting llama-server ...
start "aix-llama" "%LLAMA_BIN%\llama-server.exe" -m "%MODEL%" --host 127.0.0.1 --port %LLAMA_PORT% -c 16384 -ub 16384 -b 16384 --parallel 1 --ctx-checkpoints 0 --override-kv qwen35.attention.causal=bool:false -ngl 0 --log-file "%LOGDIR%\llama-server.log"
if errorlevel 1 (
  echo [ERROR] llama-server did not start
  exit /b 1
)

echo       waiting for the model to load ...
ping -n 31 127.0.0.1 >nul

echo [2/2] starting the decision service ...
set PYTHONPATH=%ROOT%\runtime
start "aix-decision" cmd /c "%ROOT%\venv\Scripts\python.exe -m aixdecision.server --backend llamacpp --model %ROOT%\weights\aiXdecision-261115 --llama-url http://127.0.0.1:%LLAMA_PORT% --host 127.0.0.1 --port %DECISION_PORT% >> %LOGDIR%\decision.log 2>&1"

echo       waiting for the decision service ...
ping -n 16 127.0.0.1 >nul

for /f "tokens=2" %%p in ('netstat -ano ^| findstr "LISTENING" ^| findstr ":%DECISION_PORT%"') do set FOUND2=%%p
if defined FOUND2 (
  echo [OK] the decision service is up on http://127.0.0.1:%DECISION_PORT%
) else (
  echo [WARN] the decision service did not report a listener; check %LOGDIR%\decision.log
)
endlocal
