@echo off
setlocal
cd /d %~dp0

REM 
if not exist .venv (
  py -3 -m venv .venv || python -m venv .venv
)

set PY=%CD%\.venv\Scripts\python.exe
set PIP=%CD%\.venv\Scripts\pip.exe

"%PY%" -m pip install --upgrade pip setuptools wheel
"%PIP%" install -r requirements.txt

start "organ_py" "%PY%" -m organ_py
