@echo off
setlocal

cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m analysis.dashboard.launcher %*
    goto :done
)

if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -m analysis.dashboard.launcher %*
    goto :done
)

where py >nul 2>nul
if not errorlevel 1 (
    py -3.13 -c "import sys, importlib.util; raise SystemExit(0 if (sys.version_info >= (3, 11) and sys.version_info < (3, 14) and importlib.util.find_spec('streamlit') is not None) else 1)" >nul 2>nul
    if not errorlevel 1 (
        py -3.13 -m analysis.dashboard.launcher %*
        goto :done
    )
    py -3.12 -c "import sys, importlib.util; raise SystemExit(0 if (sys.version_info >= (3, 11) and sys.version_info < (3, 14) and importlib.util.find_spec('streamlit') is not None) else 1)" >nul 2>nul
    if not errorlevel 1 (
        py -3.12 -m analysis.dashboard.launcher %*
        goto :done
    )
    py -3.11 -c "import sys, importlib.util; raise SystemExit(0 if (sys.version_info >= (3, 11) and sys.version_info < (3, 14) and importlib.util.find_spec('streamlit') is not None) else 1)" >nul 2>nul
    if not errorlevel 1 (
        py -3.11 -m analysis.dashboard.launcher %*
        goto :done
    )
    py -3 -c "import sys, importlib.util; raise SystemExit(0 if (sys.version_info >= (3, 11) and sys.version_info < (3, 14) and importlib.util.find_spec('streamlit') is not None) else 1)" >nul 2>nul
    if not errorlevel 1 (
        py -3 -m analysis.dashboard.launcher %*
        goto :done
    )
)

where python >nul 2>nul
if not errorlevel 1 (
    python -c "import sys, importlib.util; raise SystemExit(0 if (sys.version_info >= (3, 11) and sys.version_info < (3, 14) and importlib.util.find_spec('streamlit') is not None) else 1)" >nul 2>nul
    if not errorlevel 1 (
        python -m analysis.dashboard.launcher %*
        goto :done
    )
)

echo Could not find a supported Python interpreter with the MC-BRIDGE UI dependencies.
echo.
echo Install Python 3.11-3.13 or run Setup_MC-BRIDGE.bat, then try again.
pause
exit /b 1

:done
set "EXITCODE=%ERRORLEVEL%"
if not "%EXITCODE%"=="0" (
    echo.
    echo The MC-BRIDGE control panel launcher exited with code %EXITCODE%.
    echo If Streamlit is missing, install the UI dependencies with: python -m pip install -e ".[ui]"
    pause
)
exit /b %EXITCODE%
