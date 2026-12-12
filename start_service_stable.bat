@echo off
REM ============================================================================
REM  aiXdecision local decision base - stable launcher (ops wrapper)
REM
REM  WHY THIS EXISTS
REM    Measured on this machine 2026-12-12: a child process started from an
REM    interactive terminal is reclaimed when that terminal exits (bash reports
REM    SIGTERM, the process silently vanishes). SAC memory #159 records the
REM    same. Task Scheduler registration is refused (0x80070005, no elevated
REM    token in this session).
REM
REM  STABLE PATH (verified working on this machine)
REM    explorer.exe <script>  ->  the child is owned by Explorer, decoupled
REM    from the calling terminal. Explorer opens .bat via file association,
REM    so NO arguments may be passed to the target script.
REM
REM  IDEMPOTENT
REM    Probes port 8090 first. If a listener exists, exits without starting.
REM    Never double-starts. The inner script (autostart.bat) is itself
REM    idempotent and delegates to launcher.py, which is the single place
REM    where the launch flags live.
REM
REM  NO VISIBLE WINDOW
REM    The launcher starts both services with CREATE_NO_WINDOW, so neither the
REM    weights server nor the decision API owns a console. An earlier version
REM    started them with "start" from a batch file, which made Windows open a
REM    terminal tab per service; closing that tab killed the service with it.
REM
REM  USAGE
REM    (no args)  start the base (idempotent)
REM    health     probe only, never starts
REM    restart    stop existing listeners, then start
REM ============================================================================
setlocal enabledelayedexpansion

set ROOT=D:\aiXdecision
set INNER=%ROOT%\runtime\autostart.bat
set DECISION_PORT=8090
set LLAMA_PORT=8081
set LOGDIR=%ROOT%\logs

if not exist "%LOGDIR%" mkdir "%LOGDIR%" >nul 2>&1

if /I "%~1"=="health" goto :health
if /I "%~1"=="restart" goto :restart

set FOUND=
for /f "tokens=2" %%p in ('netstat -ano ^| findstr "LISTENING" ^| findstr ":%DECISION_PORT%"') do set FOUND=%%p
if defined FOUND (
  echo [SKIP] decision service already listening on %DECISION_PORT%
  goto :health
)

if not exist "%INNER%" (
  echo [ERROR] inner script not found: %INNER%
  exit /b 1
)

echo [start] launching via explorer.exe ...
start "" explorer.exe "%INNER%"
echo       waiting for the model to load and the service to bind ...
ping -n 46 127.0.0.1 >nul
goto :health

:restart
echo [restart] stopping existing listeners ...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr "LISTENING" ^| findstr ":%DECISION_PORT%"') do taskkill /PID %%p /F >nul 2>&1
for /f "tokens=5" %%p in ('netstat -ano ^| findstr "LISTENING" ^| findstr ":%LLAMA_PORT%"') do taskkill /PID %%p /F >nul 2>&1
ping -n 4 127.0.0.1 >nul
call "%~f0"
exit /b 0

:health
set FOUND=
for /f "tokens=2" %%p in ('netstat -ano ^| findstr "LISTENING" ^| findstr ":%DECISION_PORT%"') do set FOUND=%%p
if not defined FOUND (
  echo [UNAVAILABLE] no listener on %DECISION_PORT%
  exit /b 2
)
echo [OK] decision service listening on %DECISION_PORT%
curl -s -m 10 http://127.0.0.1:%DECISION_PORT%/health
echo.
exit /b 0
