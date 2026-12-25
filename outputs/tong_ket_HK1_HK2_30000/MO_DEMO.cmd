@echo off
setlocal
cd /d "%~dp0"
if not exist "research\semester_warning\launch.py" (
  if exist "..\..\research\semester_warning\launch.py" cd /d "%~dp0..\.."
)

set "PY_EXE="
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; sys.path.insert(0, 'research/oulad'); import bootstrap, streamlit, sklearn, pandas, joblib" >nul 2>&1
  if not errorlevel 1 set "PY_EXE=.venv\Scripts\python.exe"
)

if not defined PY_EXE (
  for %%C in ("py -3.12" "py -3" "python") do (
    if not defined PY_EXE (
      %%~C -c "import sys; sys.path.insert(0, 'research/oulad'); import bootstrap, streamlit, sklearn, pandas, joblib" >nul 2>&1
      if not errorlevel 1 set "PY_EXE=%%~C"
    )
  )
)

if defined PY_EXE goto run_app

set "BASE_PY="
for %%C in ("py -3.12" "py -3" "python") do (
  if not defined BASE_PY (
    %%~C -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
    if not errorlevel 1 set "BASE_PY=%%~C"
  )
)
if not defined BASE_PY goto fail

if not exist ".venv\Scripts\python.exe" (
  %BASE_PY% -m venv .venv
  if errorlevel 1 goto fail
)
if not exist ".venv\hk2_ready" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto fail
  type nul > ".venv\hk2_ready"
)
set "PY_EXE=.venv\Scripts\python.exe"

:run_app
%PY_EXE% research\semester_warning\launch.py
if errorlevel 1 goto fail
exit /b 0

:fail
echo Khong tim thay Python (>=3.10) hoac thieu thu vien khi chua co ket noi mang.
echo Xem BAT_DAU.txt de kiem tra Python va thu vien.
pause
exit /b 1
