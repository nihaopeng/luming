@echo off
REM Virtual environment setup script for Windows

echo Setting up Digital Companion virtual environment...
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python 3.8 or higher
    pause
    exit /b 1
)

REM Create virtual environment
echo Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo Error: Failed to create virtual environment
    pause
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo Error: Failed to activate virtual environment
    pause
    exit /b 1
)

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip
if errorlevel 1 (
    echo Warning: Failed to upgrade pip, continuing...
)

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo Error: Failed to install dependencies
    pause
    exit /b 1
)

REM Install development dependencies (optional)
echo Installing development dependencies...
pip install -r requirements-dev.txt
if errorlevel 1 (
    echo Warning: Failed to install development dependencies, continuing...
)

REM Install package in development mode
echo Installing package in development mode...
pip install -e .
if errorlevel 1 (
    echo Warning: Failed to install package in development mode, continuing...
)

echo.
echo ========================================
echo Virtual environment setup complete!
echo.
echo To activate the virtual environment:
echo   venv\Scripts\activate.bat
echo.
echo To run the Digital Companion:
echo   digital-companion
echo   or
echo   python -m interaction.cli.main
echo ========================================
echo.

pause