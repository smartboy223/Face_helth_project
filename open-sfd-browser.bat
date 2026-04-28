@echo off
setlocal EnableExtensions
rem Waits for backend to write sfd-port.txt, then opens the app (IPv4 — avoids localhost ::1 issues).
cd /d "%~dp0"
timeout /t 6 /nobreak >nul

set "P="
if exist "sfd-port.txt" (
  for /f "usebackq delims=" %%a in ("sfd-port.txt") do set "P=%%a"
)
if not defined P set "P=4006"

start "" "http://127.0.0.1:%P%/"
