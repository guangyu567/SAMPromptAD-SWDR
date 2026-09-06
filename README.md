# SAMPromptAD-SWDR (Inference Deployment Package)

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Minimal deployment package for **SAMPromptAD** anomaly detection inference. Optimized for production environments with support for CPU/GPU execution, no training data required.

## ✨ Features

- 🚀 **Pure Inference Mode** - Only test images and trained weights needed
- 💻 **CPU/GPU Support** - Runs on both CPU and GPU
- 📦 **Lightweight** - ~19MB codebase (excluding data and weights)
- 🔧 **Production Ready** - No training set or ground truth required
- 🎯 **Anomaly Detection** - Generates anomaly scores and heatmaps
- 🌐 **Cross-Platform** - Windows, Linux, macOS compatible
- ⚡ **SAM-Free** - Uses Fake SAM wrapper, no segment-anything dependency

## 📋 Requirements

- Python >= 3.7
- PyTorch >= 2.0.0
- 8GB RAM (CPU mode) / 4GB VRAM (GPU mode)
- See [requirements.txt](requirements.txt) for full dependencies

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/YOUR_USERNAME/SAMPromptAD-SWDR-main.git
cd SAMPromptAD-SWDR-main
conda create -n sampro_ad python=3.10 -y
conda activate sampro_ad
pip install -r requirements.txt
```

### 2. Dataset Structure

```
datasets/STWAD/gangguan/
└── test/
    ├── good/              # Normal samples
    │   └── *.png
    └── defect_type/       # Anomaly samples
        └── *.png
```

### 3. Prepare Weights

Download trained checkpoint and place it:
```
result_samprompt-ad/STWAD/k_4/checkpoint/CLS-Seed_111-gangguan-check_point.pt      # Classification task

or

https://huggingface.co/wjgasaskjk/SAMPromptAD-SWDR-checkpoint
├── CLS-Seed_111-gangguan-check_point.pt      # Classification task
└── SEG-Seed_111-gangguan-check_point.pt      # Segmentation task
```

### 4. Run Inference

**Classification Task:**
```bash
python test_cls.py --use-cpu 1  or  python test_cls.py
```

**Segmentation Task:**
```bash
python test_seg.py --use-cpu 1  or  python test_seg.py
```

## 📊 Output

After inference completes:
```
============================================================
 推理完成！共处理 50 张图像
 结果保存位置: ./result_samprompt-ad/STWAD/k_4/imgs
============================================================
```

Results include:
- Heatmaps (if `--vis True`)
- Side-by-side comparisons

## ⚙️ Configuration

### Dataset Path

Edit `datasets/mvtec.py` line 10:
```python
MVTEC2D_DIR = './datasets/STWAD'
```

### Command-line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | `STWAD` | Dataset name |
| `--class_name` | `gangguan` | Class category |
| `--use-cpu` | `0` | Use CPU (1) or GPU (0) |
| `--root-dir` | `./result_samprompt-ad` | Checkpoint directory |
| `--vis` | `True` | Generate visualizations |
| `--k-shot` | `1` | Few-shot samples |

### Example Commands

```bash
# CPU inference with visualization
python test_cls.py --use-cpu 1 --vis True

# GPU inference, custom checkpoint path
python test_seg.py --use-cpu 0 --root-dir ./my_weights

# Batch processing
python test_cls.py --use-cpu 1 --batch-size 32
```

## 📁 Project Structure

```
SAMPromptAD-SWDR-main/
├── SAMPromptAD/              # Core model (5 files + CLIPAD module)
├── datasets/                 # Dataset loaders (4 files + seeds)
├── utils/                    # Utilities (6 files)
├── result_samprompt-ad/STWAD/k_4/checkpoint/     # Weights (2 files)
├── test_cls.py              # Classification inference
├── test_seg.py              # Segmentation inference
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## 📝 Notes

- **SAM Warning**: `SAM not available, using Fake SAM` is **normal** - SAM is not used during inference
- **Ground Truth**: Not required for inference, only for evaluation metrics
- **Training Set**: Not needed - weights already contain memory bank
- **AUROC**: Skipped when no ground truth is available

## 🛠️ Troubleshooting

### CUDA Error
```bash
# Add --use-cpu 1 to use CPU mode
python test_cls.py --use-cpu 1
```

### Dataset Path Error
Check and update `MVTEC2D_DIR` in `datasets/mvtec.py`

### Missing Dependencies
```bash
pip install -r requirements.txt
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

Based on SAMPromptAD-SWDR framework for few-shot anomaly detection.

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**🎯 Perfect for:** Industrial inspection, quality control, defect detection, production deployment
