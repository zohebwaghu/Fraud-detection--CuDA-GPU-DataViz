#!/bin/bash

# GPU-Accelerated Data Analysis - Installation Script
# This script installs all required dependencies for the project

echo "=========================================="
echo "Installing Requirements for Data Analysis Project"
echo "=========================================="
echo ""

# Check if conda is available
if command -v conda &> /dev/null; then
    echo "✓ Conda detected"
    echo ""
    echo "For GPU support (RECOMMENDED), use conda:"
    echo "  conda env create -f environment.yml"
    echo "  conda activate data230_fraud_detection"
    echo ""
    read -p "Do you want to create conda environment? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Creating conda environment..."
        conda env create -f environment.yml
        echo ""
        echo "✓ Conda environment created!"
        echo "Activate it with: conda activate data230_fraud_detection"
        exit 0
    fi
fi

# Fallback to pip installation (CPU only)
echo "Installing CPU-only dependencies via pip..."
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Detect pip command (prefer python3 -m pip for reliability)
if python3 -m pip --version &> /dev/null; then
    PIP_CMD="python3 -m pip"
elif command -v pip3 &> /dev/null; then
    PIP_CMD="pip3"
elif command -v pip &> /dev/null; then
    PIP_CMD="pip"
else
    echo "❌ Error: pip not found. Please install pip first."
    echo "   Try: python3 -m ensurepip --upgrade"
    exit 1
fi

echo "Using: $PIP_CMD"
echo ""

# Install base requirements
echo "Installing base requirements..."
$PIP_CMD install --upgrade pip
$PIP_CMD install -r requirements.txt

echo ""
echo "=========================================="
echo "Installation Complete!"
echo "=========================================="
echo ""
echo "Note: GPU libraries (cudf, cupy) are not installed via pip."
echo "For GPU support, please use conda:"
echo "  conda env create -f environment.yml"
echo "  conda activate data230_fraud_detection"
echo ""
echo "The notebook will automatically fall back to pandas (CPU) if GPU libraries are not available."

