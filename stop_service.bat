@echo off
REM Stop the aiXdecision-4B local decision service (both processes).
REM Only the two ports this project owns are touched; other services are left alone.
setlocal

for %%P in (8090 8081) do (
  for /f "tokens=5" %%p in ('netstat -ano ^| findstr "LISTENING" ^| findstr ":%%P "') do (
    echo stopping PID %%p on port %%P
    taskkill /F /PID %%p >nul 2>&1
  )
)
timeout /t 2 >nul
echo done
endlocal
