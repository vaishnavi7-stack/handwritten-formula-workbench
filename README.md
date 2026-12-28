# Handwritten Formula Recognition Workbench

A deep learning desktop workbench that recognizes handwritten mathematical symbols in real time using a custom PyTorch CNN.

## Highlights
- **Model:** Custom PyTorch CNN saved in `outputs/best_math_cnn.pth` with label mappings in `outputs/class_names.json`
- **Dataset:** Trained on the [Kaggle Handwritten Math Symbols dataset](https://www.kaggle.com/datasets/xainano/handwrittenmathsymbols) (not included in repo due to size)
- **Performance:** 99.33% test accuracy across 19+ mathematical symbol classes
- **Interface:** Interactive drawing canvas built with **Tkinter** for live inference

## Tech Stack
Python · PyTorch · NumPy · Pillow · Matplotlib · scikit-learn · Tkinter

## Project Structure
```text
├── outputs/
│   ├── best_math_cnn.pth
│   └── class_names.json
├── gui demo.py
├── run_demo.bat
├── Requirements.txt
├── .gitignore
└── README.md