@echo off
REM Sets SFD_PYTHON to your Conda env (default name: tf_env) if that Python exists.
REM Node reads SFD_PYTHON in backend/server.js — no need to "conda activate" by hand.
REM
REM   SFD_CONDA_ENV   (default: tf_env)  another env:  set SFD_CONDA_ENV=myenv
REM   SFD_SKIP_CONDA=1                 skip auto-detection
REM   SFD_PYTHON=...                   already set, skipped

if /I "%SFD_SKIP_CONDA%"=="1" exit /b 0
if not "%SFD_PYTHON%"=="" exit /b 0
if "%SFD_CONDA_ENV%"=="" set "SFD_CONDA_ENV=tf_env"

if exist "%UserProfile%\miniconda3\envs\%SFD_CONDA_ENV%\python.exe" (
  set "SFD_PYTHON=%UserProfile%\miniconda3\envs\%SFD_CONDA_ENV%\python.exe"
  echo   [INFO] Using Conda env "%SFD_CONDA_ENV%" (TensorFlow/venv: Miniconda in user profile^)
  exit /b 0
)
if exist "%UserProfile%\anaconda3\envs\%SFD_CONDA_ENV%\python.exe" (
  set "SFD_PYTHON=%UserProfile%\anaconda3\envs\%SFD_CONDA_ENV%\python.exe"
  echo   [INFO] Using Conda env "%SFD_CONDA_ENV%" (Anaconda in user profile^)
  exit /b 0
)
if exist "%UserProfile%\miniforge3\envs\%SFD_CONDA_ENV%\python.exe" (
  set "SFD_PYTHON=%UserProfile%\miniforge3\envs\%SFD_CONDA_ENV%\python.exe"
  echo   [INFO] Using Conda env "%SFD_CONDA_ENV%" (Miniforge^)
  exit /b 0
)
if exist "%UserProfile%\mambaforge\envs\%SFD_CONDA_ENV%\python.exe" (
  set "SFD_PYTHON=%UserProfile%\mambaforge\envs\%SFD_CONDA_ENV%\python.exe"
  echo   [INFO] Using Conda env "%SFD_CONDA_ENV%" (Mambaforge^)
  exit /b 0
)
if exist "%LocalAppData%\miniconda3\envs\%SFD_CONDA_ENV%\python.exe" (
  set "SFD_PYTHON=%LocalAppData%\miniconda3\envs\%SFD_CONDA_ENV%\python.exe"
  echo   [INFO] Using Conda env "%SFD_CONDA_ENV%" (Miniconda in LocalAppData^)
  exit /b 0
)
if exist "%LocalAppData%\miniforge3\envs\%SFD_CONDA_ENV%\python.exe" (
  set "SFD_PYTHON=%LocalAppData%\miniforge3\envs\%SFD_CONDA_ENV%\python.exe"
  echo   [INFO] Using Conda env "%SFD_CONDA_ENV%" (Miniforge in LocalAppData^)
  exit /b 0
)
if exist "%ProgramData%\miniconda3\envs\%SFD_CONDA_ENV%\python.exe" (
  set "SFD_PYTHON=%ProgramData%\miniconda3\envs\%SFD_CONDA_ENV%\python.exe"
  echo   [INFO] Using Conda env "%SFD_CONDA_ENV%" (system Miniconda^)
  exit /b 0
)

where conda >nul 2>&1
if errorlevel 1 exit /b 0

call conda activate %SFD_CONDA_ENV% 2>nul
if errorlevel 1 exit /b 0
where python >nul 2>&1
if errorlevel 1 exit /b 0
for /f "delims=" %%P in ('where python 2^>nul') do (
  set "SFD_PYTHON=%%P"
  echo   [INFO] Using Conda env "%SFD_CONDA_ENV%" (via: conda activate^)
  exit /b 0
)
exit /b 0
