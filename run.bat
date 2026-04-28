@echo off
title Smart Face Diagnosis
setlocal EnableExtensions

echo.
echo  ============================================
echo   Smart Face Diagnosis
echo   http://127.0.0.1:4006  (or port shown in console^)
echo   See NON_IT_STRUCTURE_AR_EN.txt
echo  ============================================
echo.

cd /d "%~dp0"

if exist "%~dp0sfd-port.txt" del "%~dp0sfd-port.txt" >nul 2>&1

call "%~dp0sfd-conda-for-python.bat"

if not exist "backend\server.js" (
    echo  [ERROR] backend\server.js not found.
    echo  Keep the same project structure when moving folders.
    goto :fail
)

where node >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Node.js is not installed or not in PATH.
    echo  Install from https://nodejs.org/
    goto :fail
)

if not "%SFD_PYTHON%"=="" (
    if not exist "%SFD_PYTHON%" (
        echo  [ERROR] SFD_PYTHON points to a missing file: %SFD_PYTHON%
        echo  Check Conda env name ^(set SFD_CONDA_ENV^) or set SFD_SKIP_CONDA=1
        goto :fail
    )
) else (
    where python >nul 2>&1
    if errorlevel 1 (
        echo  [ERROR] Python is not installed or not in PATH.
        echo  See installation.txt ^(Python 3.10–3.12^) or use Conda env tf_env.
        goto :fail
    )
)

if not exist "frontend\public\assets\" (
    echo  [ERROR] frontend\public\assets is missing.
    echo  The submitted project must include the built UI ^(see installation.txt^).
    goto :fail
)

if not exist "cnn_model\improved_face_condition_model.keras" (
    echo  [ERROR] Missing: cnn_model\improved_face_condition_model.keras
    echo  Copy the full project including this file ^(large; often left out of git/email^).
    echo  The app does NOT retrain — it needs this saved model to run.
    goto :fail
)

echo  [INFO] This app loads the saved .keras model only ^(no training from zero^).
echo  [INFO] First photo may be slow while TensorFlow starts — that is normal.

echo  [INFO] Starting backend server...
echo  [INFO] Browser opens in ~6s at http://127.0.0.1:PORT ^(see console for exact port^).
echo  [INFO] This window will stay open.
echo  [INFO] Close this window or press Ctrl+C to stop localhost.
start /min "SFD-open-browser" "%~dp0open-sfd-browser.bat"
cd /d "%~dp0backend"
cmd /k "node server.js"
exit /b 0

:fail
echo.
echo  [INFO] Launcher stopped because of the error above.
echo  [INFO] Press any key to close this window.
pause >nul
exit /b 1
