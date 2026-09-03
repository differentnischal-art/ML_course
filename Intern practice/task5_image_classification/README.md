# Task 5: Image Classification with a Pre-trained Model (PyTorch)

## 📌 Overview

This task demonstrates how to use a **pre-trained deep learning model** for image classification — a core skill in production ML systems. We load the MNISTNet model trained in **Task 4** and use it to classify handwritten digit images from the MNIST test set without any retraining.

## 🖼️ Pre-trained Model

| Property | Value |
|----------|-------|
| Model | MNISTNet (from Task 4) |
| File | `../task4_neural_network/mnist_model.pth` |
| Framework | PyTorch |
| Architecture | MLP: 784 → 128 → 64 → 10 |
| Saved Accuracy | ~97–98% on MNIST test set |
| Loading Method | `torch.load()` + `load_state_dict()` |

## 🔢 Dataset

| Property | Value |
|----------|-------|
| Name | MNIST Handwritten Digits |
| Source | `torchvision.datasets.MNIST` |
| Test Samples | 10,000 images |
| Image Size | 28×28 pixels, grayscale |
| Classes | 10 (digits 0–9) |
| Preprocessing | Normalize (mean=0.1307, std=0.3081) |

## 📁 Folder Structure

```
task5_image_classification/
├── task5.ipynb        ← Main Jupyter Notebook
├── app.py             ← Streamlit interactive app
├── requirements.txt   ← Python dependencies
└── README.md          ← This file
```

> **Dependency:** Requires `../task4_neural_network/mnist_model.pth` to exist.  
> Run `task4.ipynb` first to generate it.

## 🔍 What's Covered in the Notebook

1. **Model Architecture Definition** — Re-define `MNISTNet` class (required to load state dict)
2. **Loading the Pre-trained Model:**
   - `torch.load('mnist_model.pth')`
   - `model.load_state_dict(checkpoint['model_state_dict'])`
   - `model.eval()` — disable dropout for inference
3. **Data Preparation** — MNIST test set via `torchvision` (same preprocessing as Task 4)
4. **Prediction & Class Interpretation:**
   - Run `torch.softmax()` → confidence scores
   - `torch.argmax()` → predicted class index → digit label (0–9)
5. **Visualization:**
   - 32 sample images with predicted vs true labels
   - Green title = correct, Red title = wrong
6. **Performance Evaluation:**
   - Overall accuracy
   - Per-class classification report
   - Confusion matrix heatmap
   - Per-class accuracy bar chart

## 📊 Results

| Metric | Value |
|--------|-------|
| **Test Accuracy** | ~97–98% |
| **Total Images** | 10,000 |
| **Inference Speed** | Fast (no training, CPU only) |
| **Hardest Pairs** | 4↔9, 3↔5, 7↔1 |

## 🧠 Key Concept: Pre-trained Model Loading

```python
# Step 1: Re-define the same model class
class MNISTNet(nn.Module): ...

# Step 2: Load checkpoint
checkpoint = torch.load('mnist_model.pth', map_location='cpu')

# Step 3: Restore weights
model = MNISTNet()
model.load_state_dict(checkpoint['model_state_dict'])

# Step 4: Set to eval mode (disables dropout, batchnorm updates)
model.eval()

# Step 5: Inference with no gradient tracking
with torch.no_grad():
    outputs = model(inputs)
```

## 🚀 Setup & Usage

### Prerequisites

1. Run `task4.ipynb` first to generate `mnist_model.pth`

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Jupyter Notebook

```bash
jupyter notebook task5.ipynb
```

### Run the Streamlit App

```bash
streamlit run app.py
```

The Streamlit app has two tabs:
1. **MNIST Test Set Evaluation** — Run inference on all 10K test images, view confusion matrix
2. **Upload Custom Image** — Upload your own digit image for real-time prediction

## 📦 Dependencies

```
numpy, matplotlib, seaborn, torch, torchvision, scikit-learn, Pillow, streamlit
```

## 📚 References

- [PyTorch — Saving and Loading Models](https://pytorch.org/tutorials/beginner/saving_loading_models.html)
- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)
- [torchvision.datasets](https://pytorch.org/vision/stable/datasets.html)
- [Transfer Learning with PyTorch](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
