# ∑ Formula Studio — Handwritten Math Formula Recognition Workbench

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://handwritten-formula-workbench-vath8pl9wbzmxy4bmammsh.streamlit.app/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MiniResNetSE-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Classes](https://img.shields.io/badge/Symbols-44%20Classes-1B1819?style=for-the-badge)](#supported-symbols)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-97.68%25-2E7D32?style=for-the-badge)](#model-benchmark)

An end-to-end computer vision and symbolic math workbench that takes freehand drawings of arithmetic expressions, algebraic equations, and Greek/calculus formulas, segments individual symbols with OpenCV, classifies them on CPU using a custom **44-class `MiniResNetSE`** in PyTorch, and solves them symbolically with **SymPy**.

👉 **[Try the Live Web App](https://handwritten-formula-workbench-vath8pl9wbzmxy4bmammsh.streamlit.app/)** *(supports both PC and mobile touch screens)*

---

## Live Demo Highlights

| Symbolic Equation Solving (`2π4 = y ÷ 5 ⇒ y = 40π`) | Cramped & Overlapping Segmentation (`2 × 3(7 ÷ 4) = 10.5`) |
| :---: | :---: |
| ![Symbolic Solve Demo](assets/demo_pi_equation.png) | ![Overlapping Segmentation Demo](assets/demo_overlapping.png) |
| *7 tokens · 94.3% mean confidence · 182 ms CPU* | *Contour masking eliminates neighbour stroke bleed-in* |

---

## Key Features

- **Custom `MiniResNetSE` Backbone (~1.24M params):** Lightweight residual CNN with Squeeze-and-Excitation (SE) channel attention and Global Average Pooling, achieving **97.68% test accuracy** and **97.50% Macro F1** at **4.76 ms/symbol on CPU**.
- **Robust OpenCV Segmentation Pipeline:**
  - **Contour masking** erases neighbouring strokes that bleed into tight bounding rectangles.
  - **Stacked-stroke merging** groups multi-part symbols (`=`, `÷`, `!`, `±`, `≤`, `≥`) without fusing adjacent digits.
  - **Vertical projection valley splitting** separates accidentally touching digits while protecting wide single symbols like `√`.
  - **Proportional padding (22%)** aligns live canvas crops with dataset framing.
- **Context-Aware Symbolic Solver (SymPy):** Disambiguates visually identical `X` vs. `×` using neighbour context, handles implicit multiplication (`3(7/4)`, `2π4`), factorials (`5!`), and solves equations in `x, y, z, a, b` with live LaTeX rendering.
- **Responsive Studio UI:** Built with Streamlit (`streamlit-drawable-canvas`) featuring a PC/Phone canvas size toggle, tap-friendly Clear button, live bounding-box overlay, per-token confidence bars, and dynamic `metrics.json` loading.

---

## Model Benchmark

Trained on a curated **44-class** single-symbol and stackable subset of `xainano/handwrittenmathsymbols` (up to 3,000 samples/class) with a leakage-safe stratified **70% Train / 15% Val / 15% Test** split, white-filled `RandomAffine` (`fill=255`), random morphological stroke-width augmentation, `AdamW`, `CosineAnnealingLR`, and `label_smoothing=0.05`.

| Model | Params | Val Accuracy | Test Accuracy | Macro F1 | CPU Latency (1 symbol) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BaselineMLP` | ~0.55M | Not recorded in `metrics.json` | — | — | — |
| `MathSymbolCNN` (3-Block CNN) | ~0.88M | 97.06% | — | — | — |
| **`MiniResNetSE` (Deployed)** | **1.24M** | **97.54%** | **97.68%** | **97.50%** | **4.76 ms** |

---

## Diagnostic Plots

| Training & Loss Curves | Per-Class F1-Scores |
| :---: | :---: |
| ![Training Curves](outputs/training_curves.png) | ![Per Class F1](outputs/per_class_f1.png) |

| Confusion Matrix (44 Classes) | Misclassification Error Analysis |
| :---: | :---: |
| ![Confusion Matrix](outputs/confusion_matrix.png) | ![Error Analysis](outputs/error_analysis.png) |

---

## Supported Symbols

- **Digits & Operators:** `0–9`, `+`, `-`, `×`, `÷`, `=`, `!`, `±`, `√`
- **Variables & Constants:** `x`, `y`, `z`, `a`, `b`, `π`, `e`
- **Brackets:** `(`, `)`, `[`, `]`, `{`, `}`
- **Inequalities & Calculus:** `<`, `>`, `≤`, `≥`, `≠`, `∞`, `∫`, `∑`
- **Greek:** `α`, `β`, `θ`, `Δ`, `λ`, `σ`

---

## Project Structure

```text
├── app.py                     # Streamlit Studio web app (MiniResNetSE + OpenCV + SymPy)
├── requirements.txt           # Deployment dependencies
├── notebooks/
│   └── project49_math_formula_v2.ipynb   # Training, ablation, ONNX export & diagnostics
├── outputs/
│   ├── best_math_cnn.pth      # Deployed 44-class MiniResNetSE weights (4.76 MB)
│   ├── class_names.json       # Ordered 44-class label map
│   ├── metrics.json           # Verified test accuracy, Macro F1 & latency metadata
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── per_class_f1.png
│   └── error_analysis.png
└── assets/
    ├── demo_pi_equation.png   # Live demo screenshot (2π4 = y ÷ 5)
    └── demo_overlapping.png   # Live demo screenshot (2 × 3(7 ÷ 4))