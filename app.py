import html
import json
import os
import re
import time
import cv2
import numpy as np
import streamlit as st
import sympy as sp
import torch
import torch.nn as nn
from PIL import Image
from streamlit_drawable_canvas import st_canvas
from torchvision import transforms

st.set_page_config(
    page_title="Formula Studio — Handwritten Math Workbench",
    page_icon="∑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# CUSTOM WHIMSY + FORMAL STUDIO CSS
# ==========================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,600;1,9..144,400;1,9..144,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }
    #MainMenu, footer { visibility: hidden; }

    .stApp {
        background-color: #FAF6F0;
    }
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1080px;
    }

    /* ---------- DARK ESPRESSO SIDEBAR ---------- */
    section[data-testid="stSidebar"] {
        background-color: #1B1819;
        border-right: 1px solid #2C2728;
    }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #EDE7DF !important;
    }

    /* Visible blush accents on dark-sidebar slider & toggle */
    section[data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {
        background-color: #F2CBE2 !important;
        border: 2px solid #FAF6F0 !important;
        box-shadow: 0 0 0 2px rgba(242, 203, 226, 0.25);
    }
    section[data-testid="stSidebar"] [data-baseweb="slider"] div[data-testid="stSliderThumbValue"] {
        color: #FAF6F0 !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="slider"] [data-testid="stSliderTickBar"] {
        color: #A29992 !important;
    }
    section[data-testid="stSidebar"] div[role="checkbox"],
    section[data-testid="stSidebar"] label[data-baseweb="checkbox"] > div:first-child {
        background-color: #4A4244 !important;
        border: 1px solid #6E6364 !important;
    }
    section[data-testid="stSidebar"] label[data-baseweb="checkbox"]:has(input:checked) > div:first-child {
        background-color: #F2CBE2 !important;
        border-color: #F2CBE2 !important;
    }
    section[data-testid="stSidebar"] label[data-baseweb="checkbox"]:has(input:checked) > div:first-child > div {
        background-color: #1B1819 !important;
    }

    .sb-brand {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.65rem;
        font-weight: 600;
        color: #FAF6F0;
        letter-spacing: -0.02em;
        margin: 0.25rem 0 0.1rem 0;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }
    .sb-brand-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #F2CBE2;
        display: inline-block;
    }
    .sb-tagline {
        font-size: 0.78rem;
        color: #A29992;
        margin-bottom: 1.25rem;
    }
    .sb-section {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #8C827B;
        margin: 1.2rem 0 0.55rem 0;
        padding-top: 0.9rem;
        border-top: 1px solid #2E292A;
    }
    .sb-spec-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .sb-spec {
        background: #252122;
        border: 1px solid #332D2E;
        border-radius: 12px;
        padding: 0.55rem 0.65rem;
    }
    .sb-spec-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        font-weight: 600;
        color: #FAF6F0;
    }
    .sb-spec-lbl {
        font-size: 0.68rem;
        color: #9A9088;
        margin-top: 1px;
    }
    .sb-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin-top: 0.35rem;
    }
    .sb-chip {
        background: #272324;
        border: 1px solid #3A3334;
        color: #E7DFD5;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        padding: 2px 7px;
        border-radius: 999px;
    }

    /* ---------- HEADER / GREETING ---------- */
    .top-pill-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
        background: #FFFFFF;
        border: 1px solid #E9E2D7;
        border-radius: 999px;
        padding: 0.45rem 0.9rem 0.45rem 0.65rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 2px 8px rgba(27, 24, 25, 0.03);
    }
    .pill-left {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        font-size: 0.8rem;
        color: #3E3A37;
        font-weight: 500;
    }
    .pill-badge-pink {
        background: #F4D2E6;
        color: #1B1819;
        font-weight: 600;
        font-size: 0.74rem;
        padding: 3px 11px;
        border-radius: 999px;
    }
    .pill-tags {
        display: flex;
        gap: 0.35rem;
        flex-wrap: wrap;
    }
    .pill-tag {
        background: #F4EFE7;
        color: #564F49;
        font-size: 0.72rem;
        font-weight: 500;
        padding: 3px 10px;
        border-radius: 999px;
    }
    .pill-tag-dark {
        background: #1B1819;
        color: #FAF6F0;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 3px 11px;
        border-radius: 999px;
    }

    .hero-title {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 2.35rem;
        font-weight: 500;
        letter-spacing: -0.025em;
        line-height: 1.1;
        color: #1B1819;
        margin: 0 0 0.3rem 0;
    }
    .hero-title em {
        font-style: italic;
        font-weight: 400;
        color: #5A504A;
    }
    .hero-sub {
        font-size: 0.94rem;
        color: #6B625B;
        margin: 0 0 1.2rem 0;
    }

    /* ---------- DRAFTING GRID CANVAS SHELL ---------- */
    .st-key-canvas_shell {
        background-color: #FFFDF9;
        background-image:
            linear-gradient(rgba(27, 24, 25, 0.045) 1px, transparent 1px),
            linear-gradient(90deg, rgba(27, 24, 25, 0.045) 1px, transparent 1px);
        background-size: 20px 20px;
        border: 1px solid #E5DDD1 !important;
        border-radius: 22px !important;
        padding: 1rem 1.25rem 0.95rem 1.25rem !important;
        box-shadow: 0 4px 18px rgba(27, 24, 25, 0.035);
        overflow-x: auto;
    }
    .st-key-canvas_shell iframe {
        display: block;
        margin: 0 auto;
    }
    .canvas-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.65rem;
    }
    .canvas-title {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.1rem;
        font-weight: 500;
        color: #1B1819;
    }
    .canvas-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #8A8078;
        margin-left: 0.55rem;
    }
    .canvas-dots {
        display: flex;
        gap: 6px;
        align-items: center;
    }
    .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
    .hint-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        align-items: center;
    }
    .hint-lbl {
        font-size: 0.76rem;
        color: #7D736B;
        font-weight: 600;
        margin-right: 0.15rem;
    }
    .hint-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        background: #F3EDE4;
        color: #3C3632;
        border: 1px solid #E3DACE;
        padding: 3px 10px;
        border-radius: 999px;
    }

    /* ---------- RECOGNIZED NUMBERS & EXPRESSION READOUT ---------- */
    .readout-card {
        background: #FFFFFF;
        border: 1px solid #E6DED2;
        border-radius: 22px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 4px 16px rgba(27, 24, 25, 0.035);
    }
    .readout-split {
        display: grid;
        grid-template-columns: 1.15fr 1fr;
        gap: 0.85rem;
        align-items: start;
    }
    .readout-pane {
        background: #FAF6F0;
        border: 1px solid #EAE2D6;
        border-radius: 14px;
        padding: 0.7rem 0.9rem;
        min-height: 76px;
    }
    .readout-kicker {
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #7D736B;
        margin-bottom: 0.35rem;
    }
    .readout-expr {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.4rem;
        font-weight: 600;
        color: #1B1819;
        letter-spacing: 0.01em;
        word-break: break-word;
    }
    .readout-muted {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.86rem;
        color: #8A8078;
        font-style: italic;
    }
    .num-badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.38rem;
        align-items: center;
    }
    .num-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.02rem;
        font-weight: 600;
        background: #1B1819;
        color: #FAF6F0;
        padding: 2px 11px;
        border-radius: 999px;
    }
    .readout-sub {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #6B625B;
        margin-top: 0.45rem;
    }

    /* ---------- BENTO 2x2 CARDS ---------- */
    .bento-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.75rem;
        margin-bottom: 0.85rem;
    }
    .bento-card {
        position: relative;
        overflow: hidden;
        border-radius: 20px;
        padding: 1rem 1.15rem;
        min-height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        border: 1px solid rgba(27, 24, 25, 0.05);
        box-shadow: 0 3px 10px rgba(27, 24, 25, 0.03);
    }
    .bento-yellow { background: #F5E28B; }
    .bento-sky    { background: #BFD6F6; }
    .bento-sage   { background: #BAC58B; }
    .bento-blush  { background: #F2CBE2; }

    .bento-glyph {
        position: absolute;
        right: 10px;
        bottom: -14px;
        font-family: 'Fraunces', Georgia, serif;
        font-size: 4.5rem;
        font-weight: 500;
        line-height: 1;
        color: rgba(27, 24, 25, 0.075);
        pointer-events: none;
        user-select: none;
    }
    .bento-label {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 0.96rem;
        font-weight: 500;
        color: #1B1819;
        position: relative;
        z-index: 1;
    }
    .bento-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.5rem;
        font-weight: 600;
        color: #1B1819;
        letter-spacing: -0.02em;
        position: relative;
        z-index: 1;
        margin-top: 0.25rem;
    }
    .bento-sub {
        font-size: 0.72rem;
        font-weight: 500;
        color: rgba(27, 24, 25, 0.65);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        position: relative;
        z-index: 1;
    }

    /* ---------- RESULT & TOKEN CARDS ---------- */
    .st-key-result_card {
        background: #FFFFFF;
        border: 1px solid #E6DED2 !important;
        border-radius: 22px !important;
        padding: 1.15rem 1.25rem !important;
        box-shadow: 0 4px 16px rgba(27, 24, 25, 0.035);
    }
    .card-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #7D736B;
        margin-bottom: 0.3rem;
    }
    div[data-testid="stLatex"] {
        background: #FAF6F0;
        border: 1px dashed #DFD6C8;
        border-radius: 14px;
        padding: 0.7rem 0.9rem;
        margin: 0.35rem 0 0.7rem 0;
    }
    .token-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.35rem;
    }
    .token-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        font-weight: 500;
        color: #1B1819;
        padding: 4px 11px;
        border-radius: 999px;
        border: 1px solid rgba(27, 24, 25, 0.06);
    }

    /* ---------- CUSTOM PASTEL CONFIDENCE BARS ---------- */
    .bar-row {
        margin-bottom: 0.6rem;
    }
    .bar-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        font-weight: 600;
        color: #2B2624;
        margin-bottom: 0.25rem;
        font-family: 'JetBrains Mono', monospace;
    }
    .bar-track {
        width: 100%;
        height: 11px;
        border-radius: 999px;
        background: #EFE9DF;
        overflow: hidden;
    }
    .bar-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* ---------- PILL BUTTONS ---------- */
    div.stButton > button[kind="primary"] {
        background-color: #1B1819;
        color: #FAF6F0;
        border: none;
        border-radius: 999px;
        padding: 0.7rem 1.4rem;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 600;
        font-size: 0.94rem;
        letter-spacing: 0.01em;
        width: 100%;
        box-shadow: 0 4px 12px rgba(27, 24, 25, 0.14);
        transition: transform 0.12s ease, background-color 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #363031;
        transform: translateY(-1px);
    }

    div.stButton > button[kind="secondary"] {
        background-color: #FFFFFF;
        color: #1B1819;
        border: 1px solid #D8CFC2;
        border-radius: 999px;
        padding: 0.7rem 1.2rem;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 600;
        font-size: 0.92rem;
        width: 100%;
        transition: background-color 0.15s ease;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: #F3EDE4;
        border-color: #1B1819;
    }

    button[data-baseweb="tab"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 600;
        font-size: 0.85rem;
        color: #6B625B;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #1B1819;
    }

    [data-testid="stImage"] img {
        border-radius: 14px;
        border: 1px solid #E5DDD1;
    }

    /* ---------- MOBILE LAYOUT POLISH ---------- */
    @media (max-width: 640px) {
        .block-container {
            padding-top: 1rem;
            padding-left: 0.85rem;
            padding-right: 0.85rem;
        }
        .hero-title {
            font-size: 1.75rem;
        }
        .readout-split {
            grid-template-columns: 1fr;
        }
        .st-key-canvas_shell {
            padding: 0.7rem 0.6rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 1. MODEL ARCHITECTURES & CACHED LOADER
# ==========================================
class MathSymbolCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(128 * 5 * 5, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, channels), nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.se(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


class SEBasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        out = self.relu(out + self.shortcut(x))
        return out


class MiniResNetSE(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = SEBasicBlock(32, 64, stride=2)
        self.layer2 = SEBasicBlock(64, 128, stride=2)
        self.layer3 = SEBasicBlock(128, 256, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.head(x)


@st.cache_resource
def load_model():
    with open("outputs/class_names.json", "r") as f:
        class_names = json.load(f)

    metrics = {
        "architecture": "MathSymbolCNN",
        "num_classes": len(class_names),
        "test_accuracy": 97.68,
        "macro_f1": 97.50,
        "trainable_params": 0,
    }
    if os.path.exists("outputs/metrics.json"):
        with open("outputs/metrics.json", "r") as f:
            metrics.update(json.load(f))

    state = torch.load("outputs/best_math_cnn.pth", map_location="cpu", weights_only=True)
    arch = metrics.get("architecture", "MathSymbolCNN")

    if arch == "MiniResNetSE" or any(k.startswith("stem.") for k in state.keys()):
        model = MiniResNetSE(len(class_names))
        metrics["architecture"] = "MiniResNetSE"
    else:
        model = MathSymbolCNN(len(class_names))
        metrics["architecture"] = "MathSymbolCNN"

    model.load_state_dict(state)
    model.eval()
    return model, class_names, metrics


model, CLASS_NAMES, METRICS = load_model()
TEST_ACC_STR = f"{METRICS['test_accuracy']:.2f}%"
ARCH_NAME = METRICS["architecture"]

transform = transforms.Compose([
    transforms.Resize((45, 45)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

SYMBOL_MAP = {
    "times": "*",
    "div": "/",
    "forward_slash": "/",
    "plus": "+",
    "minus": "-",
    "ascii_124": "|",
    "X": "x",
    "[": "(",
    "]": ")",
    "{": "(",
    "}": ")",
    "e": "E",
    "infty": "oo",
    "gt": ">",
    "lt": "<",
    "geq": ">=",
    "leq": "<=",
    "neq": "!=",
}

DISPLAY_MAP = {
    "times": "×",
    "div": "÷",
    "forward_slash": "/",
    "plus": "+",
    "minus": "-",
    "ascii_124": "|",
    "sqrt": "√",
    "X": "x",
    "pi": "π",
    "pm": "±",
    "gt": ">",
    "lt": "<",
    "geq": "≥",
    "leq": "≤",
    "neq": "≠",
    "infty": "∞",
    "int": "∫",
    "sum": "∑",
    "alpha": "α",
    "beta": "β",
    "theta": "θ",
    "Delta": "Δ",
    "lambda": "λ",
    "sigma": "σ",
}

LATEX_MAP = {
    "times": r"\times",
    "div": r"\div",
    "sqrt": r"\sqrt{}",
    "X": "x",
    "pi": r"\pi",
    "pm": r"\pm",
    "gt": ">",
    "lt": "<",
    "geq": r"\ge",
    "leq": r"\le",
    "neq": r"\neq",
    "infty": r"\infty",
    "int": r"\int",
    "sum": r"\sum",
    "alpha": r"\alpha",
    "beta": r"\beta",
    "theta": r"\theta",
    "Delta": r"\Delta",
    "lambda": r"\lambda",
    "sigma": r"\sigma",
    "{": r"\{",
    "}": r"\}",
}

PASTEL_CYCLE = ["#F5E28B", "#BFD6F6", "#BAC58B", "#F2CBE2"]

# ==========================================
# 2. SEGMENTATION & EVALUATION HELPERS
# ==========================================
def group_contours(contours, merge_strokes=True, overlap_thresh=0.4):
    """Pair contours with bounding boxes and only merge stacked symbols (=, ÷, ±, !, ≤, ≥)."""
    items = []
    for c in contours:
        if cv2.contourArea(c) > 20:
            items.append({"box": list(cv2.boundingRect(c)), "contours": [c]})
    if not items:
        return []

    items.sort(key=lambda it: it["box"][0])
    if not merge_strokes:
        return items

    median_h = np.median([it["box"][3] for it in items])

    def is_stackable(b):
        _, _, w, h = b
        return (h / max(w, 1)) < 0.75 or h < 0.35 * median_h

    merged = [items[0]]
    for curr in items[1:]:
        px, py, pw, ph = merged[-1]["box"]
        x, y, w, h = curr["box"]

        h_overlap = min(px + pw, x + w) - max(px, x)
        v_overlap = min(py + ph, y + h) - max(py, y)
        h_ratio = h_overlap / max(min(pw, w), 1)
        v_ratio = max(v_overlap, 0) / max(min(ph, h), 1)

        if h_ratio >= overlap_thresh and v_ratio < 0.25 and (
            is_stackable(merged[-1]["box"]) or is_stackable(curr["box"])
        ):
            nx, ny = min(px, x), min(py, y)
            nx2, ny2 = max(px + pw, x + w), max(py + ph, y + h)
            merged[-1]["box"] = [nx, ny, nx2 - nx, ny2 - ny]
            merged[-1]["contours"].extend(curr["contours"])
        else:
            merged.append(curr)

    return merged


def isolate_symbol_crop(gray, item):
    """Mask out neighbouring strokes that bleed into the bounding rectangle."""
    x, y, w, h = item["box"]
    mask = np.zeros((h, w), dtype=np.uint8)
    shifted = [c - np.array([[[x, y]]]) for c in item["contours"]]
    cv2.drawContours(mask, shifted, -1, 255, thickness=cv2.FILLED)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    raw_crop = gray[y:y+h, x:x+w]
    return np.where(mask == 255, raw_crop, 255).astype(np.uint8)


def split_if_touching(crop, box, median_h, stroke_width):
    """Split two accidentally touching digits at their thinnest vertical valley."""
    x, y, w, h = box
    if (w / max(h, 1)) <= 1.45 or h < 0.45 * median_h:
        return [(crop, box)]

    ink = (crop < 180).astype(np.uint8)
    col_sum = ink.sum(axis=0)
    start, end = int(w * 0.25), int(w * 0.75)
    if end <= start:
        return [(crop, box)]

    split_col = start + int(np.argmin(col_sum[start:end]))
    if col_sum[split_col] > max(3, int(stroke_width * 1.4)):
        return [(crop, box)]

    left_ink, right_ink = ink[:, :split_col], ink[:, split_col:]
    if not left_ink.any() or not right_ink.any():
        return [(crop, box)]

    ly = np.where(left_ink.any(axis=1))[0]
    ry = np.where(right_ink.any(axis=1))[0]
    left_h = ly[-1] - ly[0] + 1
    right_h = ry[-1] - ry[0] + 1

    if left_h < 0.5 * h or right_h < 0.5 * h:
        return [(crop, box)]

    parts = []
    for sub_crop, x_offset in [(crop[:, :split_col], 0), (crop[:, split_col:], split_col)]:
        ys, xs = np.where(sub_crop < 180)
        if len(xs) == 0:
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        parts.append((sub_crop[y0:y1, x0:x1], (x + x_offset + x0, y + y0, x1 - x0, y1 - y0)))

    return parts if len(parts) == 2 else [(crop, box)]


def disambiguate_x_times(symbols):
    """Use neighbouring context to resolve visually identical 'X' and 'times'."""
    out = list(symbols)
    n = len(out)
    has_eq = "=" in out
    ops = {"+", "-", "=", "gt", "lt", "geq", "leq", "neq", "div", "times", "pm"}

    for i, s in enumerate(out):
        prev_s = out[i - 1] if i > 0 else None
        next_s = out[i + 1] if i < n - 1 else None
        if s == "X":
            if prev_s and next_s and prev_s.isdigit() and next_s.isdigit() and not has_eq:
                out[i] = "times"
        elif s == "times":
            if (
                prev_s is None
                or next_s is None
                or prev_s in ops
                or next_s in ops
                or prev_s in {"(", "[", "{"}
                or next_s in {")", "]", "}"}
            ):
                out[i] = "X"
    return out


def extract_readout(symbols):
    display_tokens = [DISPLAY_MAP.get(str(s), str(s)) for s in symbols]
    raw = "".join(display_tokens)
    spaced = re.sub(r"([+\-×÷=/<>≤≥≠±])", r" \1 ", raw)
    spaced = re.sub(r"\s+", " ", spaced).strip()
    numbers = re.findall(r"\d+(?:\.\d+)?", raw)
    raw_digits = [str(s) for s in symbols if str(s).isdigit()]
    return spaced, numbers, raw_digits


def symbols_to_sympy_string(symbols):
    """Convert predicted tokens to a SymPy string with sqrt(), factorials, and inequalities."""
    mapped = []
    i = 0
    while i < len(symbols):
        tok = str(symbols[i])
        if tok == "sqrt" and i + 1 < len(symbols):
            nxt = SYMBOL_MAP.get(str(symbols[i + 1]), str(symbols[i + 1]))
            mapped.append(f"sqrt({nxt})")
            i += 2
            continue
        mapped.append(SYMBOL_MAP.get(tok, tok))
        i += 1

    right_vars = {"x", "y", "z", "a", "b", "pi", "E", "("}
    left_vars = {"x", "y", "z", "a", "b", "pi", "E", ")", "!"}

    tokens = []
    for tok in mapped:
        if tokens:
            prev = tokens[-1]
            prev_is_num = prev.isdigit()
            curr_is_num = tok.isdigit()
            curr_is_fn = tok.startswith("sqrt(")
            if (prev_is_num and (tok in right_vars or curr_is_fn)) or (
                prev in left_vars and (curr_is_num or tok in right_vars or curr_is_fn)
            ):
                tokens.append("*")
        tokens.append(tok)

    expr_str = "".join(tokens)
    expr_str = re.sub(r"(\d+)!", r"factorial(\1)", expr_str)
    return expr_str


def fallback_latex(symbols):
    return " ".join(LATEX_MAP.get(str(s), str(s)) for s in symbols)


def evaluate_expression(symbols):
    expr_str = symbols_to_sympy_string(symbols)
    ineq_ops = ("<=", ">=", "!=", "<", ">")
    try:
        for op in ineq_ops:
            if op in expr_str:
                parts = expr_str.split(op, 1)
                if len(parts) == 2 and all(p.strip() for p in parts):
                    lhs = sp.sympify(parts[0])
                    rhs = sp.sympify(parts[1])
                    rel_map = {
                        "<=": sp.LessThan,
                        ">=": sp.GreaterThan,
                        "!=": sp.Ne,
                        "<": sp.StrictLessThan,
                        ">": sp.StrictGreaterThan,
                    }
                    rel = rel_map[op](lhs, rhs)
                    latex_rel = sp.latex(rel)
                    free_syms = sorted(rel.free_symbols, key=lambda s: s.name)
                    if len(free_syms) == 1:
                        sol = sp.solve_univariate_inequality(rel, free_syms[0], relational=False)
                        return latex_rel, sp.latex(sol)
                    if not free_syms:
                        return latex_rel, "True" if bool(rel) else "False"
                    return latex_rel, None

        if "=" in expr_str:
            parts = expr_str.split("=")
            if len(parts) == 2 and all(p.strip() for p in parts):
                display_eq = sp.Eq(
                    sp.sympify(parts[0], evaluate=False),
                    sp.sympify(parts[1], evaluate=False),
                    evaluate=False,
                )
                solve_eq = sp.Eq(sp.sympify(parts[0]), sp.sympify(parts[1]))
                free_syms = sorted(solve_eq.free_symbols, key=lambda s: s.name)
                if len(free_syms) == 1:
                    var = free_syms[0]
                    sols = sp.solve(solve_eq, var)
                    if sols:
                        sol_str = ", ".join(sp.latex(s) for s in sols)
                        return sp.latex(display_eq), f"{sp.latex(var)} = {sol_str}"
                return sp.latex(display_eq), None
            return fallback_latex(symbols), None

        display_expr = sp.sympify(expr_str, evaluate=False)
        eval_expr = sp.sympify(expr_str)
        val = eval_expr.evalf()
        if val.is_number and val.is_real and val.is_finite:
            val_f = float(val)
            val_str = str(int(val_f)) if val_f.is_integer() else f"{val_f:.4g}"
            return sp.latex(display_expr), val_str
        return sp.latex(display_expr), sp.latex(sp.simplify(eval_expr))
    except Exception:
        return fallback_latex(symbols), None


def render_readout_card(spaced_expr=None, numbers=None, raw_digits=None):
    if spaced_expr is None:
        st.markdown(
            """
            <div class="readout-card">
                <div class="readout-split">
                    <div class="readout-pane">
                        <div class="readout-kicker">Recognized Expression</div>
                        <div class="readout-muted">Waiting for your strokes…</div>
                    </div>
                    <div class="readout-pane">
                        <div class="readout-kicker">Recognized Numbers</div>
                        <div class="readout-muted">Digits appear here clearly</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    expr_html = html.escape(spaced_expr) if spaced_expr else "—"
    if numbers:
        badges = "".join(f'<span class="num-badge">{html.escape(n)}</span>' for n in numbers)
        num_content = f'<div class="num-badge-row">{badges}</div>'
        if raw_digits and len(raw_digits) != len(numbers):
            joined_digits = ", ".join(html.escape(d) for d in raw_digits)
            num_content += f'<div class="readout-sub">Individual digits: {joined_digits}</div>'
    else:
        num_content = '<div class="readout-muted">No digits detected</div>'

    st.markdown(
        f"""
        <div class="readout-card">
            <div class="readout-split">
                <div class="readout-pane">
                    <div class="readout-kicker">Recognized Expression</div>
                    <div class="readout-expr">{expr_html}</div>
                </div>
                <div class="readout-pane">
                    <div class="readout-kicker">Recognized Numbers</div>
                    {num_content}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_bento_grid(sym_val, sym_sub, conf_val, conf_sub, lat_val, lat_sub, status_val, status_sub):
    st.markdown(
        f"""
        <div class="bento-grid">
            <div class="bento-card bento-yellow">
                <div class="bento-glyph">∑</div>
                <div class="bento-label">Symbols:</div>
                <div class="bento-value">{sym_val}</div>
                <div class="bento-sub">{sym_sub}</div>
            </div>
            <div class="bento-card bento-blush">
                <div class="bento-glyph">✦</div>
                <div class="bento-label">Confidence:</div>
                <div class="bento-value">{conf_val}</div>
                <div class="bento-sub">{conf_sub}</div>
            </div>
            <div class="bento-card bento-sage">
                <div class="bento-glyph">∫</div>
                <div class="bento-label">Latency:</div>
                <div class="bento-value">{lat_val}</div>
                <div class="bento-sub">{lat_sub}</div>
            </div>
            <div class="bento-card bento-sky">
                <div class="bento-glyph">π</div>
                <div class="bento-label">Status:</div>
                <div class="bento-value">{status_val}</div>
                <div class="bento-sub">{status_sub}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# 3. DARK ESPRESSO SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">∑ formula<span class="sb-brand-dot"></span></div>
        <div class="sb-tagline">Handwritten math recognition workbench</div>
        <div class="sb-section">Brush & Segmentation</div>
        """,
        unsafe_allow_html=True,
    )
    stroke_width = st.slider("Pen thickness", 2, 10, 5)
    merge_strokes = st.toggle("Merge stacked strokes (=, ÷, !, ±)", value=True)

    chips_html = "".join(
        f'<span class="sb-chip">{html.escape(DISPLAY_MAP.get(str(c), str(c)))}</span>'
        for c in CLASS_NAMES
    )
    st.markdown(
        f"""
        <div class="sb-section">Model Architecture</div>
        <div class="sb-spec-grid">
            <div class="sb-spec">
                <div class="sb-spec-val">{TEST_ACC_STR}</div>
                <div class="sb-spec-lbl">Test accuracy</div>
            </div>
            <div class="sb-spec">
                <div class="sb-spec-val">{len(CLASS_NAMES)}</div>
                <div class="sb-spec-lbl">Classes</div>
            </div>
            <div class="sb-spec">
                <div class="sb-spec-val">{html.escape(ARCH_NAME)}</div>
                <div class="sb-spec-lbl">Backbone</div>
            </div>
            <div class="sb-spec">
                <div class="sb-spec-val">CPU</div>
                <div class="sb-spec-lbl">Runtime</div>
            </div>
        </div>
        <div class="sb-section">Supported Symbols ({len(CLASS_NAMES)})</div>
        <div class="sb-chips">{chips_html}</div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# 4. TOP PILL BAR & EDITORIAL GREETING
# ==========================================
st.markdown(
    f"""
    <div class="top-pill-bar">
        <div class="pill-left">
            <span class="pill-badge-pink">✦ Studio v2</span>
            <span>PyTorch {html.escape(ARCH_NAME)} · {len(CLASS_NAMES)} Classes · CPU Inference</span>
        </div>
        <div class="pill-tags">
            <span class="pill-tag">OpenCV</span>
            <span class="pill-tag">SymPy</span>
            <span class="pill-tag">Kaggle Dataset</span>
            <span class="pill-tag-dark">vaishnavi7-stack</span>
        </div>
    </div>
    <h1 class="hero-title">Draw something <em>curious.</em></h1>
    <p class="hero-sub">Sketch an arithmetic expression, equation (<em>x, y, z</em>), or Greek/calculus formula—we segment each stroke, classify it with {html.escape(ARCH_NAME)}, and solve it.</p>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 5. RESPONSIVE DRAFTING CANVAS
# ==========================================
if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

size_col1, size_col2 = st.columns([1.4, 1], vertical_alignment="center")
with size_col1:
    st.markdown(
        '<span class="hint-lbl">Canvas size (switch to Compact on phone):</span>',
        unsafe_allow_html=True,
    )
with size_col2:
    canvas_mode = st.segmented_control(
        "Canvas size",
        options=["Wide (PC)", "Compact (Phone)"],
        default="Wide (PC)",
        label_visibility="collapsed",
    )

is_compact = canvas_mode == "Compact (Phone)"
canvas_w, canvas_h = (330, 260) if is_compact else (860, 360)

with st.container(border=True, key="canvas_shell"):
    st.markdown(
        f"""
        <div class="canvas-header">
            <div>
                <span class="canvas-title">Drafting Canvas</span>
                <span class="canvas-meta">{canvas_w} × {canvas_h}</span>
            </div>
            <span class="canvas-dots">
                <span class="dot" style="background:#F5E28B;"></span>
                <span class="dot" style="background:#F2CBE2;"></span>
                <span class="dot" style="background:#BAC58B;"></span>
                <span class="dot" style="background:#BFD6F6;"></span>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=stroke_width,
        stroke_color="#1B1819",
        background_color="#FFFFFF",
        height=canvas_h,
        width=canvas_w,
        drawing_mode="freedraw",
        return_image_data=True,
        key=f"formula_canvas_{st.session_state.canvas_key}_{'mob' if is_compact else 'pc'}",
    )

st.write("")
act_hints, act_clear, act_run = st.columns([2.2, 0.75, 1.15], vertical_alignment="center")
with act_hints:
    st.markdown(
        """
        <div class="hint-row">
            <span class="hint-lbl">Try sketching:</span>
            <span class="hint-pill">x + 1 = 7</span>
            <span class="hint-pill">√4 + 3</span>
            <span class="hint-pill">x > 3</span>
            <span class="hint-pill">2π4 = y ÷ 5</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with act_clear:
    if st.button("Clear", type="secondary"):
        st.session_state.canvas_key += 1
        st.rerun()
with act_run:
    run_btn = st.button("✦   Recognize & Solve", type="primary")

st.write("")

# ==========================================
# 6. RESULTS PANEL (BELOW CANVAS)
# ==========================================
res_left, res_right = st.columns([1.2, 1], gap="large")

if run_btn:
    if canvas_result.image_data is None:
        with res_left:
            render_readout_card()
        with res_right:
            render_bento_grid("—", "No input", "—", "Average", "—", "CPU pass", "Idle", "Draw first")
        st.warning("Sketch a formula on the drafting canvas first.")
    else:
        t0 = time.perf_counter()
        rgba = canvas_result.image_data.astype(np.uint8)
        gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)

        _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        items = group_contours(contours, merge_strokes=merge_strokes)

        if not items:
            with res_left:
                render_readout_card()
            with res_right:
                render_bento_grid("0", "Detected", "—", "Average", "—", "CPU pass", "Empty", "Try again")
            st.warning("No symbols detected. Try drawing with slightly firmer strokes.")
        else:
            median_h = np.median([it["box"][3] for it in items])
            annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            raw_symbols, confs, boxes_out = [], [], []

            segments = []
            for item in items:
                isolated = isolate_symbol_crop(gray, item)
                segments.extend(
                    split_if_touching(isolated, tuple(item["box"]), median_h, stroke_width)
                )

            for crop, (x, y, w, h) in segments:
                pad = max(8, int(max(w, h) * 0.22))
                size = max(w, h) + 2 * pad
                square = np.full((size, size), 255, dtype=np.uint8)
                y_off, x_off = (size - h) // 2, (size - w) // 2
                square[y_off:y_off+h, x_off:x_off+w] = crop

                resized = cv2.resize(square, (45, 45), interpolation=cv2.INTER_AREA)
                _, resized = cv2.threshold(resized, 235, 255, cv2.THRESH_BINARY)

                tensor = transform(Image.fromarray(resized)).unsqueeze(0)
                with torch.no_grad():
                    probs = torch.softmax(model(tensor), dim=1)[0]
                    conf, idx = torch.max(probs, dim=0)

                raw_symbols.append(CLASS_NAMES[idx.item()])
                confs.append(conf.item() * 100)
                boxes_out.append((x, y, w, h))

            symbols = disambiguate_x_times(raw_symbols)

            for sym, conf_pct, (x, y, w, h) in zip(symbols, confs, boxes_out):
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (27, 24, 25), 2)
                label = f"{sym} {conf_pct:.0f}%"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                ly = max(y - 6, th + 6)
                cv2.rectangle(annotated, (x, ly - th - 5), (x + tw + 8, ly + 3), (139, 226, 245), -1)
                cv2.putText(
                    annotated, label, (x + 4, ly - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (27, 24, 25), 1, cv2.LINE_AA
                )

            latency_ms = (time.perf_counter() - t0) * 1000
            avg_conf = sum(confs) / len(confs)
            spaced_expr, numbers, raw_digits = extract_readout(symbols)
            latex_expr, result = evaluate_expression(symbols)

            with res_left:
                render_readout_card(spaced_expr, numbers, raw_digits)
                with st.container(border=True, key="result_card"):
                    st.markdown('<div class="card-kicker">Typeset Result</div>', unsafe_allow_html=True)
                    if result is not None:
                        sep = r"\;\Rightarrow\;" if "=" in latex_expr else "="
                        st.latex(f"{latex_expr} {sep} {result}")
                    else:
                        st.latex(latex_expr)

                    pills_html = "".join(
                        f'<span class="token-pill" style="background:{PASTEL_CYCLE[i % 4]};">'
                        f'{html.escape(DISPLAY_MAP.get(str(sym), str(sym)))} · {c:.0f}%</span>'
                        for i, (sym, c) in enumerate(zip(symbols, confs))
                    )
                    st.markdown(
                        f'<div class="card-kicker" style="margin-top:0.25rem;">Detected Tokens</div>'
                        f'<div class="token-row">{pills_html}</div>',
                        unsafe_allow_html=True,
                    )

            with res_right:
                render_bento_grid(
                    f"{len(symbols)}",
                    "Segmented tokens",
                    f"{avg_conf:.1f}%",
                    "Mean confidence",
                    f"{latency_ms:.0f} ms",
                    "CPU inference",
                    "Solved" if result is not None else "Parsed",
                    "SymPy ready" if result is not None else "Symbolic view",
                )

            st.write("")
            tab1, tab2 = st.tabs(["Bounding Boxes", "Confidence Bars"])
            with tab1:
                st.image(annotated, channels="BGR", use_container_width=True)
            with tab2:
                bars_html = "".join(
                    f"""
                    <div class="bar-row">
                        <div class="bar-meta">
                            <span>{html.escape(DISPLAY_MAP.get(str(sym), str(sym)))}</span>
                            <span>{c:.1f}%</span>
                        </div>
                        <div class="bar-track">
                            <div class="bar-fill" style="width:{min(max(c, 2), 100):.1f}%; background:{PASTEL_CYCLE[i % 4]};"></div>
                        </div>
                    </div>
                    """
                    for i, (sym, c) in enumerate(zip(symbols, confs))
                )
                st.markdown(bars_html, unsafe_allow_html=True)
else:
    with res_left:
        render_readout_card()
        with st.container(border=True, key="result_card"):
            st.markdown(
                """
                <div class="card-kicker">Typeset Preview</div>
                <p style="font-family:'Fraunces',Georgia,serif; font-size:1.15rem; color:#2B2624; margin:0.25rem 0 0.45rem 0;">
                    Your formula, <em>cleanly typeset.</em>
                </p>
                <p style="font-size:0.86rem; color:#6B625B; margin:0; line-height:1.5;">
                    Draw across the grid canvas and press <strong>Recognize & Solve</strong> to view the
                    recognized numbers, LaTeX solution, pastel token chips, full-width bounding boxes, and CPU timing.
                </p>
                """,
                unsafe_allow_html=True,
            )
    with res_right:
        render_bento_grid(
            "—",
            "Awaiting strokes",
            TEST_ACC_STR,
            "Model test acc",
            "—",
            "CPU inference",
            "Ready",
            "Draw to begin",
        )