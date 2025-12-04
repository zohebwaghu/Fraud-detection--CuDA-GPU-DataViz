# Installation Guide

This guide provides instructions for installing all dependencies for the GPU-Accelerated Bank Transaction Fraud Detection Analysis project.

## Prerequisites

- **Python 3.8+** (Python 3.10 recommended)
- **NVIDIA GPU with CUDA support** (for GPU acceleration)
- **CUDA Toolkit 11.8 or 12.x** (for GPU acceleration)

## Installation Methods

### Method 1: Conda (Recommended for GPU Support)

Conda is the recommended method for installing GPU-accelerated libraries (cuDF, CuPy) as it handles CUDA dependencies automatically.

#### Option A: Create New Conda Environment

```bash
# Create environment from environment.yml
conda env create -f environment.yml

# Activate the environment
conda activate data230_fraud_detection
```

#### Option B: Manual Conda Installation

```bash
# For CUDA 11.8
conda install -c rapidsai -c conda-forge -c nvidia cudf=23.08 python=3.10 cudatoolkit=11.8

# For newer CUDA versions
conda install -c rapidsai -c conda-forge -c nvidia cudf python=3.10 cudatoolkit=11.8

# Install additional dependencies
conda install pandas numpy matplotlib seaborn jupyter ipykernel
```

### Method 2: Pip (CPU Fallback)

If you don't have GPU support or prefer pip:

```bash
# Install base requirements (CPU-only)
pip install -r requirements.txt
```

**Note:** GPU libraries (cudf, cupy) are not easily installed via pip. For GPU support, use conda.

### Method 3: Automated Installation Script

Run the installation script:

```bash
# Make script executable (Linux/Mac)
chmod +x install_requirements.sh

# Run the script
./install_requirements.sh
```

On Windows, you can run the commands manually or use Git Bash.

## Verify Installation

### Check GPU Support

Run this in Python to verify GPU libraries:

```python
try:
    import cudf
    import cupy as cp
    print(f"✓ GPU acceleration enabled")
    print(f"✓ GPU Device: {cp.cuda.Device(0).compute_capability}")
    print(f"✓ GPU Memory: {cp.cuda.Device(0).mem_info[1] / 1024**3:.2f} GB")
except ImportError:
    print("⚠ GPU libraries not found. Running in CPU mode.")
```

### Check All Dependencies

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import jupyter

print("✓ All dependencies installed successfully!")
```

## Troubleshooting

### GPU Libraries Not Found

If you see warnings about missing GPU libraries:
- The notebook will automatically fall back to pandas (CPU mode)
- For GPU support, ensure you have:
  - NVIDIA GPU with CUDA support
  - CUDA Toolkit installed
  - Installed via conda (recommended)

### CUDA Version Mismatch

If you encounter CUDA version issues:
1. Check your CUDA version: `nvcc --version`
2. Install the matching cuDF version:
   - CUDA 11.x: `pip install cudf-cu11` or use conda
   - CUDA 12.x: `pip install cudf-cu12` or use conda

### Conda Environment Issues

If conda environment creation fails:
```bash
# Update conda
conda update conda

# Try creating environment again
conda env create -f environment.yml
```

## Project Structure After Installation

```
finalproject/
├── Data_visualization (1).ipynb
├── PROJECT_REPORT.md
├── requirements.txt              # Pip requirements
├── environment.yml               # Conda environment
├── install_requirements.sh      # Installation script
├── INSTALLATION.md              # This file
└── output_images/               # Visualization outputs
```

## Next Steps

1. **Activate environment** (if using conda):
   ```bash
   conda activate data230_fraud_detection
   ```

2. **Launch Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

3. **Open the notebook**: `Data_visualization (1).ipynb`

4. **Run all cells** to generate visualizations (saved to `output_images/`)

## Support

For issues with:
- **RAPIDS/cuDF**: Visit [RAPIDS Documentation](https://rapids.ai/start.html)
- **CUDA**: Visit [NVIDIA CUDA Documentation](https://docs.nvidia.com/cuda/)
- **Python packages**: Check individual package documentation

