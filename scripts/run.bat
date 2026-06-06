@echo off
setlocal

REM run.bat is inside the scripts folder
set "SCRIPT_DIR=%~dp0"
set "PROJECT_DIR=%SCRIPT_DIR%.."
set "PYTHON_EXE=%PROJECT_DIR%\.venv\Scripts\python.exe"

if not exist "%PROJECT_DIR%" (
    echo [ERROR] PROJECT_DIR not found:
    echo %PROJECT_DIR%
    pause
    exit /b 1
)

if not exist "%PYTHON_EXE%" (
    echo [ERROR] PYTHON_EXE not found:
    echo %PYTHON_EXE%
    pause
    exit /b 1
)

cd /d "%PROJECT_DIR%"

if not exist "scripts\federated_vga.py" (
    echo [ERROR] Missing file: scripts\federated_vga.py
    pause
    exit /b 1
)

if not exist "scripts\federated_baseline.py" (
    echo [ERROR] Missing file: scripts\federated_baseline.py
    pause
    exit /b 1
)

if not exist "configs\federated_vga_seed62.yaml" (
    echo [ERROR] Missing file: configs\federated_vga_seed62.yaml
    pause
    exit /b 1
)

if not exist "configs\federated_vga_seed72.yaml" (
    echo [ERROR] Missing file: configs\federated_vga_seed72.yaml
    pause
    exit /b 1
)

if not exist "configs\federated_vga_seed82.yaml" (
    echo [ERROR] Missing file: configs\federated_vga_seed82.yaml
    pause
    exit /b 1
)

if not exist "configs\federated_convnext_base_seed42.yaml" (
    echo [ERROR] Missing file: configs\federated_convnext_base_seed42.yaml
    pause
    exit /b 1
)

if not exist "configs\federated_convnext_base_seed52.yaml" (
    echo [ERROR] Missing file: configs\federated_convnext_base_seed52.yaml
    pause
    exit /b 1
)

if not exist "configs\federated_convnext_base_seed62.yaml" (
    echo [ERROR] Missing file: configs\federated_convnext_base_seed62.yaml
    pause
    exit /b 1
)

if not exist "configs\federated_convnext_base_seed72.yaml" (
    echo [ERROR] Missing file: configs\federated_convnext_base_seed72.yaml
    pause
    exit /b 1
)

if not exist "configs\federated_convnext_base_seed82.yaml" (
    echo [ERROR] Missing file: configs\federated_convnext_base_seed82.yaml
    pause
    exit /b 1
)

echo ==================================================
echo Running FedVGA multi-seed experiments
echo ==================================================

echo [1/8] seed 62
"%PYTHON_EXE%" -u "scripts\federated_vga.py" --config "configs\federated_vga_seed62.yaml"
if errorlevel 1 goto :error

echo [2/8] seed 72
"%PYTHON_EXE%" -u "scripts\federated_vga.py" --config "configs\federated_vga_seed72.yaml"
if errorlevel 1 goto :error

echo [3/8] seed 82
"%PYTHON_EXE%" -u "scripts\federated_vga.py" --config "configs\federated_vga_seed82.yaml"
if errorlevel 1 goto :error

echo [4/8] seed 42
"%PYTHON_EXE%" -u "scripts\federated_baseline.py" --config "configs\federated_convnext_base_seed42.yaml"
if errorlevel 1 goto :error

echo [5/8] seed 52
"%PYTHON_EXE%" -u "scripts\federated_baseline.py" --config "configs\federated_convnext_base_seed52.yaml"
if errorlevel 1 goto :error

echo [6/8] seed 62
"%PYTHON_EXE%" -u "scripts\federated_baseline.py" --config "configs\federated_convnext_base_seed62.yaml"
if errorlevel 1 goto :error

echo [7/8] seed 72
"%PYTHON_EXE%" -u "scripts\federated_baseline.py" --config "configs\federated_convnext_base_seed72.yaml"
if errorlevel 1 goto :error

echo [8/8] seed 82
"%PYTHON_EXE%" -u "scripts\federated_baseline.py" --config "configs\federated_convnext_base_seed82.yaml"
if errorlevel 1 goto :error

echo ==================================================
echo All runs finished successfully
echo ==================================================
pause
exit /b 0

:error
echo ==================================================
echo Experiment stopped due to an error.
echo ==================================================
pause
exit /b 1