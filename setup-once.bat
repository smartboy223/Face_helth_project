@echo off
title Smart Face Diagnosis — first-time Python setup
setlocal EnableExtensions
cd /d "%~dp0"

call "%~dp0sfd-conda-for-python.bat"

echo.
echo  ============================================
echo   Install Python packages (one time per PC^)
echo   TensorFlow may take a few minutes.
echo  ============================================
echo.

if not "%SFD_PYTHON%"=="" (
  "%SFD_PYTHON%" -m pip install --upgrade pip
  "%SFD_PYTHON%" -m pip install -r requirements.txt
  goto :done
)

where python >nul 2>&1
if not errorlevel 1 (
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  goto :done
)
where py >nul 2>&1
if not errorlevel 1 (
  py -3 -m pip install --upgrade pip
  py -3 -m pip install -r requirements.txt
  goto :done
)

echo  [ERROR] Python not found. Install Python 3.10-3.12 from python.org
echo  and check "Add to PATH", then run this file again.
goto :end

:done
echo.
echo  Done. You can double-click run.bat to start the app.
:end
echo.
pause
