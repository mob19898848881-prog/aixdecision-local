@echo off
REM SPDX-License-Identifier: Apache-2.0
REM Start the aiXdecision-261115 local decision service.
REM
REM Layer 1: llama-server serves the GGUF weights. The flags are not optional:
REM   --override-kv qwen35.attention.causal=bool:false
REM       the full-attention layers attend over the whole prompt while the linear-attention layers stay
REM       causal, exactly as in training. Reading the prompt causally costs the model about 26 points.
REM   --parallel 1           a second slot would batch another prompt into this one
REM   --ctx-checkpoints 0    no context checkpoint split, the prompt must stay whole
REM   -ub 16384              the micro-batch must hold the whole prompt
REM A stock server that splits the prompt costs the model about 7.7 points on DecideBench.
REM
REM The model is a single forward pass per decision and generates nothing, so the prompt evaluation speed is
REM the whole latency: on this machine the CPU build does about 130-175 prompt tokens per second.
REM
REM Layer 2: the decision server renders the prompt, asks llama-server for the option-letter log-probabilities at
REM the read-out position, and turns them into the Luna Decisions answer.
setlocal

set ROOT=D:\aiXdecision
set MODEL=%ROOT%\weights\gguf\aiXdecision-261115-Q4_K_M.gguf
set LLAMA_BIN=%ROOT%\tools\llamacpp-cpu
set LLAMA_PORT=8081
set DECISION_PORT=8090
set NGL=0

REM 用 GPU 时把 LLAMA_BIN 指向 CUDA 构建并设 NGL=99（显存需 >= 2.6GB）
if /I "%~1"=="gpu" (
  set LLAMA_BIN=%ROOT%\tools\llamacpp-cuda124
  set NGL=99
)

if not exist "%MODEL%" (
  echo [ERROR] GGUF not found: %MODEL%
  exit /b 1
)
if not exist "%LLAMA_BIN%\llama-server.exe" (
  echo [ERROR] llama-server not found: %LLAMA_BIN%
  echo         pass "gpu" to use the CUDA build
  exit /b 1
)

echo ============================================
echo  aiXdecision-261115 local decision service
echo ============================================
echo  model    : %MODEL%
echo  runtime  : %LLAMA_BIN%  (-ngl %NGL%)
echo  llama    : http://127.0.0.1:%LLAMA_PORT%
echo  decision : http://127.0.0.1:%DECISION_PORT%
echo.

echo [1/2] starting llama-server ...
start "aix-llama" "%LLAMA_BIN%\llama-server.exe" -m "%MODEL%" --host 127.0.0.1 --port %LLAMA_PORT% -c 16384 -ub 16384 -b 16384 --parallel 1 --ctx-checkpoints 0 --override-kv qwen35.attention.causal=bool:false -ngl %NGL% --log-file "%ROOT%\logs\llama-server.log"

echo       waiting for the model to load ...
ping -n 31 127.0.0.1 >nul

echo [2/2] starting the decision server ...
set PYTHONPATH=%ROOT%\runtime
start "aix-decision" cmd /k "%ROOT%\venv\Scripts\python.exe -m aixdecision.server --backend llamacpp --model %ROOT%\weights\aiXdecision-261115 --llama-url http://127.0.0.1:%LLAMA_PORT% --host 127.0.0.1 --port %DECISION_PORT%"

echo.
echo health : curl http://127.0.0.1:%DECISION_PORT%/health
echo api    : curl http://127.0.0.1:%DECISION_PORT%/v1/decisions
echo verify : python %ROOT%\runtime\verify_service.py
echo A/B    : python %ROOT%\runtime\ab_verify.py
endlocal
