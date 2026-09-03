import streamlit as st
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
from PIL import Image, ImageOps

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Task 5: Image Classification", page_icon="🖼️", layout="wide")
st.title("🖼️ Task 5: Image Classification with Pre-trained Model")
st.markdown("Load the pre-trained MNISTNet from Task 4 and classify handwritten digit images.")

# ── Model Architecture (must match Task 4 exactly) ────────────────────────────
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

# ── Load Pre-trained Model ────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = MNISTNet()
    possible_paths = [
        os.path.join(os.path.dirname(__file__), "..", "task4_neural_network", "mnist_model.pth"),
        os.path.join("task4_neural_network", "mnist_model.pth"),
        "mnist_model.pth",
        "../task4_neural_network/mnist_model.pth"
    ]
    model_path = next((p for p in possible_paths if os.path.exists(p)), None)
    if not model_path:
        return None, None, "mnist_model.pth not found. Run task4.ipynb first to train and save the model!"

    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model, checkpoint.get("test_accuracy", None), None
    except Exception as e:
        return None, None, f"Error loading model: {e}"

model, saved_acc, error = load_model()

if error:
    st.error(f"❌ {error}")
    st.stop()

acc_str = f"{saved_acc:.2f}%" if isinstance(saved_acc, float) else "N/A"
st.success(f"✅ Pre-trained model loaded! Saved training accuracy: {acc_str}")

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("📋 Pre-trained Model Info")
st.sidebar.markdown(f"""
**Model:** MNISTNet (PyTorch MLP)  
**Saved from:** Task 4  
**Architecture:**  
- Linear(784→128, ReLU)  
- Linear(128→64, ReLU)  
- Linear(64→10)  

**Saved accuracy:** {acc_str}
""")

tab1, tab2 = st.tabs(["📂 MNIST Test Set Evaluation", "📤 Upload Custom Image"])

# ── Tab 1: MNIST Test Set ──────────────────────────────────────────────────────
with tab1:
    st.subheader("Evaluate on MNIST Test Set")
    n_samples = st.slider("Number of test samples to display", 8, 64, 32, 8)

    if st.button("🚀 Run Inference on MNIST Test Set"):
        with st.spinner("Loading MNIST and running predictions..."):
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
            test_ds = torchvision.datasets.MNIST(root="./data", train=False,
                                                  download=True, transform=transform)
            test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

            all_preds, all_labels, all_probs = [], [], []
            with torch.no_grad():
                for imgs, labels in test_loader:
                    logits = model(imgs)
                    probs  = torch.softmax(logits, dim=1)
                    _, pred = torch.max(logits, 1)
                    all_preds.extend(pred.numpy())
                    all_labels.extend(labels.numpy())
                    all_probs.extend(probs.numpy())

            all_preds  = np.array(all_preds)
            all_labels = np.array(all_labels)
            all_probs  = np.array(all_probs)

        acc = accuracy_score(all_labels, all_preds) * 100
        col1, col2, col3 = st.columns(3)
        col1.metric("Overall Accuracy", f"{acc:.2f}%")
        col2.metric("Total Samples", f"{len(all_labels):,}")
        col3.metric("Correct", f"{(all_preds == all_labels).sum():,}")

        # Sample images
        st.subheader(f"Sample Predictions (first {n_samples})")
        sample_imgs = [test_ds[i][0].squeeze().numpy() for i in range(n_samples)]
        cols = 8
        rows = n_samples // cols
        fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 2))
        for i, ax in enumerate(axes.flatten()):
            ax.imshow(sample_imgs[i], cmap="gray")
            true, pred = all_labels[i], all_preds[i]
            conf = all_probs[i, pred] * 100
            color = "#2ecc71" if true == pred else "#e74c3c"
            ax.set_title(f"T:{true} P:{pred}\n{conf:.0f}%",
                        fontsize=8, color=color, fontweight="bold")
            ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Confusion Matrix
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(all_labels, all_preds)
        fig2, ax2 = plt.subplots(figsize=(9, 7))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                   xticklabels=range(10), yticklabels=range(10), ax=ax2)
        ax2.set_xlabel("Predicted")
        ax2.set_ylabel("True")
        ax2.set_title("Confusion Matrix — Pre-trained MNIST Model")
        st.pyplot(fig2)
        plt.close()

# ── Tab 2: Upload Custom Image ────────────────────────────────────────────────
with tab2:
    st.subheader("📤 Upload Your Own Digit Image")
    uploaded = st.file_uploader("Upload PNG/JPG (will be resized to 28×28)",
                                 type=["png", "jpg", "jpeg"])
    MEAN, STD = 0.1307, 0.3081

    if uploaded:
        img = Image.open(uploaded).convert("L")
        img = ImageOps.invert(img)
        img_r = img.resize((28, 28), Image.LANCZOS)
        arr = (np.array(img_r, dtype=np.float32) / 255.0 - MEAN) / STD
        t   = torch.tensor(arr).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            logits = model(t)
            probs  = torch.softmax(logits, dim=1).numpy()[0]
            pred   = int(np.argmax(probs))

        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(img_r, caption="Preprocessed (28×28)", width=150)
            st.metric("🎯 Predicted Digit", str(pred))
            st.metric("Confidence", f"{probs[pred]*100:.1f}%")
        with col2:
            fig3, ax3 = plt.subplots(figsize=(8, 4))
            colors = ["#e74c3c" if i == pred else "#3498db" for i in range(10)]
            ax3.bar(range(10), probs * 100, color=colors, edgecolor="white")
            ax3.set_xticks(range(10))
            ax3.set_xlabel("Digit")
            ax3.set_ylabel("Confidence (%)")
            ax3.set_title("Top Prediction Confidence")
            st.pyplot(fig3)
            plt.close()

st.markdown("---")
st.caption("Task 5 | ML Internship | Pre-trained PyTorch Image Classifier")
