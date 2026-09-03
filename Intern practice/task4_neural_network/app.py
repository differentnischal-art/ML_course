import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import io

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Task 4: Neural Network", page_icon="🧠", layout="wide")
st.title("🧠 Task 4: MNIST Neural Network — Digit Classifier")
st.markdown("Upload a handwritten digit image (28×28) and get a prediction from the trained PyTorch MLP.")

# ── Model Definition ──────────────────────────────────────────────────────────
class MNISTNet(nn.Module):
    def __init__(self):
        super(MNISTNet, self).__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),  nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 10)
        )
    def forward(self, x):
        return self.network(x)

import os

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = MNISTNet()
    possible_paths = [
        os.path.join(os.path.dirname(__file__), "mnist_model.pth"),
        "mnist_model.pth",
        os.path.join("task4_neural_network", "mnist_model.pth"),
    ]
    model_path = next((p for p in possible_paths if os.path.exists(p)), None)
    if not model_path:
        return None, None, "mnist_model.pth not found. Run Task 4 notebook first to train and save the model."

    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        saved_acc = checkpoint.get("test_accuracy", "N/A")
        return model, saved_acc, None
    except Exception as e:
        return None, None, f"Error loading model: {e}"

model, saved_acc, error = load_model()

if error:
    st.error(f"❌ {error}")
    st.stop()

st.success(f"✅ Model loaded! Saved test accuracy: {saved_acc:.2f}%" if isinstance(saved_acc, float) else "✅ Model loaded!")

# ── Sidebar: Model Info ───────────────────────────────────────────────────────
st.sidebar.header("📋 Model Info")
st.sidebar.markdown("""
**Architecture:** MNISTNet  
- Input: 784 (28×28)  
- Dense(128, ReLU) + Dropout  
- Dense(64, ReLU) + Dropout  
- Dense(10, logits)  

**Framework:** PyTorch  
**Trained on:** MNIST (60K images)  
""")

# ── Upload Image ──────────────────────────────────────────────────────────────
st.subheader("📤 Upload a Handwritten Digit Image")
uploaded = st.file_uploader("Upload a PNG/JPG image (28×28 grayscale preferred)",
                             type=["png", "jpg", "jpeg"])

MEAN, STD = 0.1307, 0.3081

if uploaded:
    img = Image.open(uploaded).convert("L")          # Grayscale
    img = ImageOps.invert(img)                        # White digit on black → black on white
    img_resized = img.resize((28, 28), Image.LANCZOS)

    # Preprocess
    img_arr = np.array(img_resized, dtype=np.float32) / 255.0
    img_arr = (img_arr - MEAN) / STD
    tensor  = torch.tensor(img_arr).unsqueeze(0).unsqueeze(0)  # (1,1,28,28)

    # Predict
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).numpy()[0]
        pred   = np.argmax(probs)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(img_resized, caption="Uploaded Image (28×28)", width=150)
        st.metric("🎯 Predicted Digit", str(pred))
        st.metric("Confidence", f"{probs[pred]*100:.1f}%")

    with col2:
        st.subheader("Prediction Confidence per Digit")
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = ["#e74c3c" if i == pred else "#3498db" for i in range(10)]
        bars = ax.bar(range(10), probs * 100, color=colors, edgecolor="white")
        ax.set_xticks(range(10))
        ax.set_xlabel("Digit Class")
        ax.set_ylabel("Confidence (%)")
        ax.set_title("Model Confidence per Class")
        for bar, p in zip(bars, probs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   f"{p*100:.1f}%", ha="center", va="bottom", fontsize=8)
        st.pyplot(fig)
        plt.close()
else:
    st.info("👆 Upload an image to get a prediction. Draw a digit on paper or use an MNIST sample.")

# ── Training Curve Info ───────────────────────────────────────────────────────
st.subheader("ℹ️ About the Model")
st.markdown("""
This model was trained in **Task 4** for 10 epochs on the MNIST dataset:
- **Training samples:** 60,000 images
- **Test samples:** 10,000 images  
- **Optimizer:** Adam (lr=0.001)
- **Loss:** CrossEntropyLoss
- **Final test accuracy:** ~97–98%

Run the `task4.ipynb` notebook to retrain and update `mnist_model.pth`.
""")

st.markdown("---")
st.caption("Task 4 | ML Internship | PyTorch Neural Network — MNIST")
