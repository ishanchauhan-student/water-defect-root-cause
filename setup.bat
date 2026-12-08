@echo off
cd /d "%~dp0"
set PY=
for %%V in (3.12 3.11 3.10) do (
  if not defined PY (
    py -%%V --version >nul 2>nul && set PY=py -%%V
  )
)
if not defined PY set PY=python
echo Using: %PY%
if not exist .venv\Scripts\python.exe (
  %PY% -m venv .venv
  if errorlevel 1 (echo Could not create venv. Install Python 3.12 from python.org & pause & exit /b 1)
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (echo pip install failed - see error above & pause & exit /b 1)
python doctor.py
pause
