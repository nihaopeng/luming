#!/bin/bash
# Virtual environment setup script for Linux/macOS

echo "Setting up Digital Companion virtual environment..."
echo

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed or not in PATH"
    echo "Please install Python 3.8 or higher"
    exit 1
fi

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
if [ $? -ne 0 ]; then
    echo "Error: Failed to create virtual environment"
    exit 1
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
if [ $? -ne 0 ]; then
    echo "Error: Failed to activate virtual environment"
    exit 1
fi

# Upgrade pip
echo "Upgrading pip..."
python -m pip install --upgrade pip
if [ $? -ne 0 ]; then
    echo "Warning: Failed to upgrade pip, continuing..."
fi

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "Error: Failed to install dependencies"
    exit 1
fi

# Install development dependencies (optional)
echo "Installing development dependencies..."
pip install -r requirements-dev.txt
if [ $? -ne 0 ]; then
    echo "Warning: Failed to install development dependencies, continuing..."
fi

# Install package in development mode
echo "Installing package in development mode..."
pip install -e .
if [ $? -ne 0 ]; then
    echo "Warning: Failed to install package in development mode, continuing..."
fi

echo
echo "========================================"
echo "Virtual environment setup complete!"
echo
echo "To activate the virtual environment:"
echo "  source venv/bin/activate"
echo
echo "To run the Digital Companion:"
echo "  digital-companion"
echo "  or"
echo "  python -m interaction.cli.main"
echo "========================================"
echo