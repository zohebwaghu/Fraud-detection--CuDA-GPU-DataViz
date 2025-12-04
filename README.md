<<<<<<< HEAD
# GPU-Accelerated Bank Transaction Fraud Detection Analysis

A comprehensive data analysis project using GPU-accelerated computing (RAPIDS cuDF) for bank transaction fraud detection.

## Quick Start

### Installation

**Option 1: Conda (Recommended for GPU)**
```bash
conda env create -f environment.yml
conda activate data230_fraud_detection
```

**Option 2: Automated Script**
```bash
chmod +x install_requirements.sh
./install_requirements.sh
```

**Option 3: Pip (CPU only)**
```bash
pip install -r requirements.txt
```

See [INSTALLATION.md](INSTALLATION.md) for detailed instructions.

### Running the Analysis

1. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```

2. Open `Data_visualization (1).ipynb`

3. Run all cells to generate visualizations

4. All plots will be saved to `output_images/` folder

## Project Structure

```
finalproject/
├── Data_visualization (1).ipynb    # Main analysis notebook
├── PROJECT_REPORT.md                # Comprehensive project report
├── README.md                        # This file
├── INSTALLATION.md                  # Detailed installation guide
├── requirements.txt                 # Pip requirements (CPU fallback)
├── environment.yml                  # Conda environment (GPU support)
├── install_requirements.sh        # Automated installation script
└── output_images/                  # Visualization outputs
    ├── fraud_distribution.png
    ├── numeric_histograms.png
    ├── correlation_heatmap.png
    └── [additional visualizations]
```

## Features

- ✅ **GPU Acceleration**: Uses RAPIDS cuDF for fast data processing
- ✅ **Automatic Fallback**: Falls back to pandas if GPU libraries unavailable
- ✅ **Comprehensive Analysis**: EDA, visualizations, and insights
- ✅ **High-Quality Outputs**: All plots saved at 300 DPI
- ✅ **Complete Documentation**: Project report with code snippets

## Dataset

- **File**: `Bank_Transaction_Fraud_Detection.csv`
- **Size**: 42,978 rows × 24 columns
- **Target**: `Is_Fraud` (binary classification)
- **Fraud Rate**: 4.92%

## Requirements

- Python 3.8+ (3.10 recommended)
- NVIDIA GPU with CUDA (for GPU acceleration)
- CUDA Toolkit 11.8 or 12.x (for GPU acceleration)

## Documentation

- **[PROJECT_REPORT.md](PROJECT_REPORT.md)**: Complete project report with findings
- **[INSTALLATION.md](INSTALLATION.md)**: Detailed installation instructions

## License

This project is for educational purposes.

## Author

Data Analysis Team - Data230 Final Project

=======
# Fraud-detection--CuDA-GPU-DataViz
>>>>>>> df0f2867f34955082e24546141988c704509dc70
