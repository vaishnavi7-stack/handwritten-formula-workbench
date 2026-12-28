import json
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
    page_title="Handwritten Formula Workbench",
    page_icon="∑",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================
# CUSTOM STYLING
# ==========================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }
    #MainMenu, footer { visibility: hidden; }

    .hero-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        background: #EAE6DF;
        color: #3F3F46;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.25rem 0;
        color: #18181B;
    }
    .hero-sub {
        color: #52525B;
        font-size: 0.98rem;
        margin-bottom: 1.5rem;
    }
    .result-card {
        background: #FFFFFF;
        border: 1px solid #E4E1DA;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03);
        margin-bottom: 1rem;
    }
    .card-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #71717A;
        margin-bottom: 0.4rem;
    }
    .metric-row {
        display: flex;
        gap: 0.75rem;
        margin-bottom: 1rem;
    }
    .metric-box {
        flex: 1;
        background: #FFFFFF;
        border: 1px solid #E4E1DA;
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }
    .metric-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.15rem;
        font-weight: 600;
        color: #18181B;
    }
    .metric-lbl {
        font-size: 0.75rem;
        color: #71717A;
    }
    div.stButton > button[kind="primary"] {
        background-color: #18181B;
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.25rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #3F3F46;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 1. MODEL DEFINITION & CACHED LOADER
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


@st.cache_resource
def load_model():
    with open("outputs/class_names.json", "r") as f:
        class_names = json.load(f)
    model = MathSymbolCNN(len(class_names))
    model.load_state_dict(
        torch.load("outputs/best_math_cnn.pth", map_location="cpu", weights_only=True)
    )
    model.eval()
    return model, class_names


model, CLASS_NAMES = load_model()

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
}

# ==========================================
# 2. SEGMENTATION & EVALUATION HELPERS
# ==========================================
def merge_overlapping_boxes(boxes, overlap_thresh=0.4):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[0])
    merged = [list(boxes[0])]
    for x, y, w, h in boxes[1:]:
        px, py, pw, ph = merged[-1]
        overlap = min(px + pw, x + w) - max(px, x)
        min_w = max(min(pw, w), 1)
        if overlap / min_w >= overlap_thresh:
            nx, ny = min(px, x), min(py, y)
            nx2, ny2 = max(px + pw, x + w), max(py + ph, y + h)
            merged[-1] = [nx, ny, nx2 - nx, ny2 - ny]
        else:
            merged.append([x, y, w, h])
    return [tuple(b) for b in merged]


def evaluate_expression(symbols):
    mapped = [SYMBOL_MAP.get(s, s) for s in symbols]
    expr_str = "".join(mapped)
    if "=" in expr_str:
        return expr_str, None
    try:
        expr = sp.sympify(expr_str)
        val = expr.evalf()
        if val.is_number:
            val_str = str(int(val)) if val == int(val) else f"{float(val):.4g}"
            return sp.latex(expr), val_str
        return sp.latex(expr), str(sp.simplify(expr))
    except Exception:
        return expr_str, None


# ==========================================
# 3. HEADER
# ==========================================
st.markdown(
    """
    <div class="hero-badge">PYTORCH CNN · 99.33% TEST ACCURACY · OPENCV + SYMPY</div>
    <h1 class="hero-title">Handwritten Formula Workbench</h1>
    <p class="hero-sub">Draw a mathematical expression below to segment symbols, classify them in real time, and compute the result.</p>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 4. MAIN TWO-COLUMN WORKSPACE
# ==========================================
left_col, right_col = st.columns([1.25, 1], gap="large")

with left_col:
    ctrl1, ctrl2 = st.columns([1.2, 1])
    with ctrl1:
        stroke_width = st.slider("Pen thickness", 2, 8, 4)
    with ctrl2:
        st.write("")
        merge_strokes = st.toggle("Merge stacked strokes (=, ÷)", value=True)

    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=stroke_width,
        stroke_color="#18181B",
        background_color="#FFFFFF",
        height=280,
        width=620,
        drawing_mode="freedraw",
        return_image_data=True,
        key="formula_canvas",
    )

    run_btn = st.button("Recognize & Solve", type="primary")

    with st.expander("Supported symbol classes"):
        st.markdown(" ".join(f"`{c}`" for c in CLASS_NAMES))

with right_col:
    if run_btn:
        if canvas_result.image_data is None:
            st.warning("Draw a formula on the canvas first.")
        else:
            t0 = time.perf_counter()
            rgba = canvas_result.image_data.astype(np.uint8)
            gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)

            _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 20]

            if not boxes:
                st.warning("No symbols detected. Try drawing with slightly firmer strokes.")
            else:
                boxes = merge_overlapping_boxes(boxes) if merge_strokes else sorted(boxes, key=lambda b: b[0])
                annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                symbols, confs = [], []

                for x, y, w, h in boxes:
                    crop = gray[y:y+h, x:x+w]
                    size = max(w, h) + 4
                    square = np.full((size, size), 255, dtype=np.uint8)
                    y_off, x_off = (size - h) // 2, (size - w) // 2
                    square[y_off:y_off+h, x_off:x_off+w] = crop

                    resized = cv2.resize(square, (45, 45), interpolation=cv2.INTER_AREA)
                    _, resized = cv2.threshold(resized, 235, 255, cv2.THRESH_BINARY)

                    tensor = transform(Image.fromarray(resized)).unsqueeze(0)
                    with torch.no_grad():
                        probs = torch.softmax(model(tensor), dim=1)[0]
                        conf, idx = torch.max(probs, dim=0)

                    sym = CLASS_NAMES[idx.item()]
                    conf_pct = conf.item() * 100
                    symbols.append(sym)
                    confs.append(conf_pct)

                    cv2.rectangle(annotated, (x, y), (x + w, y + h), (24, 24, 27), 2)
                    cv2.putText(
                        annotated, f"{sym} {conf_pct:.0f}%", (x, max(y - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (24, 24, 27), 1, cv2.LINE_AA
                    )

                latency_ms = (time.perf_counter() - t0) * 1000
                avg_conf = sum(confs) / len(confs)
                latex_expr, result = evaluate_expression(symbols)

                # Rendered formula card
                st.markdown('<div class="result-card"><div class="card-label">Recognized & Evaluated</div>', unsafe_allow_html=True)
                if result is not None:
                    st.latex(f"{latex_expr} = {result}")
                else:
                    st.latex(latex_expr)
                st.markdown("</div>", unsafe_allow_html=True)

                # Engineering metrics
                st.markdown(
                    f"""
                    <div class="metric-row">
                        <div class="metric-box">
                            <div class="metric-val">{len(symbols)}</div>
                            <div class="metric-lbl">Symbols</div>
                        </div>
                        <div class="metric-box">
                            <div class="metric-val">{avg_conf:.1f}%</div>
                            <div class="metric-lbl">Avg Confidence</div>
                        </div>
                        <div class="metric-box">
                            <div class="metric-val">{latency_ms:.0f} ms</div>
                            <div class="metric-lbl">CPU Inference</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Inspector tabs
                tab1, tab2 = st.tabs(["Bounding Boxes", "Confidence Breakdown"])
                with tab1:
                    st.image(annotated, channels="BGR", use_container_width=True)
                with tab2:
                    for sym, c in zip(symbols, confs):
                        st.progress(min(int(c), 100), text=f"Symbol `{sym}` — {c:.1f}%")
    else:
        st.markdown(
            """
            <div class="result-card">
                <div class="card-label">Output Preview</div>
                <p style="color:#71717A; margin:0.5rem 0 0 0; font-size:0.93rem;">
                    Draw an expression like <code>2 + 3 * 4</code> on the canvas and click
                    <strong>Recognize & Solve</strong> to inspect the LaTeX output, CPU latency,
                    and bounding-box detections.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )