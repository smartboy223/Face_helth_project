@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo.
echo   Smart Face Diagnosis - checking project (after zip/unzip^)
echo   ------------------------------------------------------
set ERR=0

call :ckfile "backend\server.js"
call :ckfile "backend\inference.py"
call :ckfile "backend\inference_worker.py"
call :ckfile "cnn_model\improved_face_condition_model.keras"
call :ckfile "cnn_model\class_names.json"
call :ckfile "frontend\public\index.html"
if not exist "frontend\public\assets\*.*" (
  echo   [MISSING or EMPTY]  frontend\public\assets\
  set ERR=1
) else (
  echo   [OK]  frontend\public\assets\ (not empty^)
)
call :ckfile "requirements.txt"

if exist "cnn_model\improved_face_condition_model.keras" (
  for %%F in ("cnn_model\improved_face_condition_model.keras") do (
    if %%~zF LSS 1000000 (
      echo   [WARN]  Model file is under 1 MB - may be corrupted.
    )
  )
)

echo.
if %ERR% neq 0 (
  echo   Fix missing items, then re-zip (include cnn_model\*.keras and frontend\public\assets\^).
  echo.
  pause
  exit /b 1
)
echo   All required files are present. Next:
echo     1^) Install Node + Python, then double-click  setup-once.bat
echo     2^) Double-click  run.bat
echo.
exit /b 0

:ckfile
if exist %~1 (
  echo   [OK]  %~1
) else (
  echo   [MISSING]  %~1
  set ERR=1
)
exit /b 0
