@echo off
setlocal EnableExtensions EnableDelayedExpansion

cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "MC_BRIDGE_PYTHON="
set "LAUNCH_AFTER=1"
set "USE_FREEZE=0"
set "INSTALL_EXTRAS=ui"

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--no-launch" (
    set "LAUNCH_AFTER=0"
    shift
    goto parse_args
)
if /I "%~1"=="--freeze" (
    set "USE_FREEZE=1"
    shift
    goto parse_args
)
if /I "%~1"=="--dev" (
    set "INSTALL_EXTRAS=ui,dev"
    shift
    goto parse_args
)
if /I "%~1"=="--help" (
    call :print_usage
    exit /b 0
)
if /I "%~1"=="/?" (
    call :print_usage
    exit /b 0
)
echo Unknown option: %~1
call :print_usage
exit /b 2

:args_done
echo.
echo === MC-BRIDGE v1.1 one-click setup ===
echo Repository: %CD%
echo.

if not exist "setup_env.py" (
    echo Missing setup_env.py. Run this batch file from the MC-BRIDGE repository root.
    goto fail
)

if not exist "setup_project.py" (
    echo Missing setup_project.py. Run this batch file from the MC-BRIDGE repository root.
    goto fail
)

if exist ".venv\Scripts\python.exe" (
    call :try_python ".venv\Scripts\python.exe"
    if defined MC_BRIDGE_PYTHON goto have_python
    echo Existing .venv uses an unsupported Python version.
    echo MC-BRIDGE requires Python 3.11, 3.12, or 3.13.
    echo Rename or remove .venv, then rerun this setup file with a supported Python installed.
    goto fail
)

call :try_python py -3.13
if defined MC_BRIDGE_PYTHON goto have_python
call :try_python py -3.12
if defined MC_BRIDGE_PYTHON goto have_python
call :try_python py -3.11
if defined MC_BRIDGE_PYTHON goto have_python
call :try_python py -3
if defined MC_BRIDGE_PYTHON goto have_python
call :try_python python
if defined MC_BRIDGE_PYTHON goto have_python

echo Could not find Python 3.11, 3.12, or 3.13.
echo Install a supported Python version and make it available through PATH or the py launcher.
goto fail

:have_python
echo Using Python:
%MC_BRIDGE_PYTHON% -c "import sys; print('  ' + sys.executable + ' (' + sys.version.split()[0] + ')')"
if errorlevel 1 goto fail

echo.
echo [1/4] Creating or updating the local virtual environment...
if "%USE_FREEZE%"=="1" (
    %MC_BRIDGE_PYTHON% setup_env.py --use-freeze --extras %INSTALL_EXTRAS% --editable
) else (
    %MC_BRIDGE_PYTHON% setup_env.py --extras %INSTALL_EXTRAS% --editable
)
if errorlevel 1 goto fail

if not exist ".venv\Scripts\python.exe" (
    echo setup_env.py completed, but .venv\Scripts\python.exe was not found.
    goto fail
)

echo.
echo [2/4] Validating packages and creating project folders...
".venv\Scripts\python.exe" setup_project.py
if errorlevel 1 goto fail

echo.
echo [3/4] Verifying control panel dependencies...
".venv\Scripts\python.exe" -c "import importlib.util; required=('streamlit','altair','numpy','scipy','pandas','matplotlib','yaml'); missing=[name for name in required if importlib.util.find_spec(name) is None]; print('OK: ' + ', '.join(required) if not missing else 'Missing: ' + ', '.join(missing)); raise SystemExit(1 if missing else 0)"
if errorlevel 1 goto fail

echo.
echo [4/4] Setup complete.
echo.
if "%LAUNCH_AFTER%"=="1" (
    echo Launching the MC-BRIDGE control panel...
    call "%~dp0Launch_MC-BRIDGE.bat"
    set "LAUNCH_EXIT=!ERRORLEVEL!"
    exit /b !LAUNCH_EXIT!
)

echo Launch skipped. Start the control panel later with:
echo   Launch_MC-BRIDGE.bat
echo.
pause
exit /b 0

:print_usage
echo.
echo Usage:
echo   Setup_MC-BRIDGE.bat
echo   Setup_MC-BRIDGE.bat --no-launch
echo   Setup_MC-BRIDGE.bat --freeze
echo   Setup_MC-BRIDGE.bat --dev
echo.
echo Options:
echo   --no-launch   Install and validate only; do not start Streamlit afterward.
echo   --freeze      Use requirements.lock.txt for the resolved dependency snapshot.
echo   --dev         Also install development tools such as pytest, ruff, mypy, and Jupyter.
echo.
exit /b 0

:try_python
set "CANDIDATE=%*"
%CANDIDATE% -c "import sys; raise SystemExit(0 if ((3, 11) <= sys.version_info[:2] < (3, 14)) else 1)" >nul 2>nul
if not errorlevel 1 set "MC_BRIDGE_PYTHON=%CANDIDATE%"
exit /b 0

:fail
echo.
echo Setup failed.
echo Review the error above. After fixing it, rerun:
echo   Setup_MC-BRIDGE.bat
echo.
pause
exit /b 1
