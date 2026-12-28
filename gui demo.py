import json
import tkinter as tk
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torchvision import transforms

# ==========================================
# 1. LOAD TRAINED MODEL (OFFLINE / CPU)
# ==========================================
class MathSymbolCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(128 * 5 * 5, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

with open("outputs/class_names.json", "r") as f:
    CLASS_NAMES = json.load(f)

model = MathSymbolCNN(len(CLASS_NAMES))
model.load_state_dict(torch.load("outputs/best_math_cnn.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((45, 45)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ==========================================
# 2. TKINTER DRAWING WORKBENCH
# ==========================================
class FormulaWorkbenchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Project 49 - Handwritten Formula Recognition Workbench")
        self.width, self.height = 650, 220

        self.canvas = tk.Canvas(root, width=self.width, height=self.height, bg="white", cursor="cross")
        self.canvas.pack(padx=10, pady=10)

        self.image = Image.new("L", (self.width, self.height), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.last_x, self.last_y = None, None

        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset_pos)

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=5)
        tk.Button(btn_frame, text="Recognize Formula", command=self.recognize, width=18, bg="#4CAF50", fg="white", font=("Arial", 11, "bold")).pack(side=tk.LEFT, padx=8)
        tk.Button(btn_frame, text="Clear", command=self.clear_canvas, width=12, font=("Arial", 11)).pack(side=tk.LEFT, padx=8)

        self.result_var = tk.StringVar(value="Draw a formula (e.g., 2 + 3 - 1) and click Recognize")
        tk.Label(root, textvariable=self.result_var, font=("Arial", 14, "bold"), fg="#1a1a1a").pack(pady=8)

        self.detail_var = tk.StringVar(value="")
        tk.Label(root, textvariable=self.detail_var, font=("Arial", 10), fg="#555555").pack(pady=(0, 10))

    def start_draw(self, event):
        self.last_x, self.last_y = event.x, event.y

    def paint(self, event):
        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(self.last_x, self.last_y, event.x, event.y, width=3, fill="black", capstyle=tk.ROUND, smooth=True)
            self.draw.line([self.last_x, self.last_y, event.x, event.y], fill=0, width=3)
        self.last_x, self.last_y = event.x, event.y

    def reset_pos(self, event):
        self.last_x, self.last_y = None, None

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.width, self.height), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.result_var.set("Draw a formula and click Recognize")
        self.detail_var.set("")

    def recognize(self):
        img = np.array(self.image)
        _, thresh = cv2.threshold(img, 180, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 20]
        if not boxes:
            self.result_var.set("No symbols detected!")
            return

        boxes = sorted(boxes, key=lambda b: b[0])
        symbols, details = [], []

        for x, y, w, h in boxes:
            crop = img[y:y+h, x:x+w]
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
            symbols.append(sym)
            details.append(f"{sym} ({conf.item()*100:.0f}%)")

        self.result_var.set("Recognized:  " + " ".join(symbols))
        self.detail_var.set("Confidences: " + " | ".join(details))

if __name__ == "__main__":
    root = tk.Tk()
    app = FormulaWorkbenchApp(root)
    root.mainloop()