# Task 4: Implement a Simple Neural Network (PyTorch)

## 📌 Overview

This task builds, trains, and evaluates a **feedforward Neural Network (MLP)** for handwritten digit classification using **PyTorch**. The model is trained on the MNIST dataset and saved as `mnist_model.pth` for use in **Task 5**.

## 🧠 Model Architecture

```
Input (784) → Linear(128) → ReLU → Dropout(0.2)
           → Linear(64)  → ReLU → Dropout(0.2)
           → Linear(10)  → [CrossEntropyLoss includes Softmax]
```

| Layer | Input → Output | Activation |
|-------|---------------|------------|
| Flatten | 1×28×28 → 784 | — |
| Linear 1 | 784 → 128 | ReLU |
| Dropout | 20% | — |
| Linear 2 | 128 → 64 | ReLU |
| Dropout | 20% | — |
| Linear 3 | 64 → 10 | — (logits) |

**Total parameters:** ~109,386

## 🔢 Training Details

| Property | Value |
|----------|-------|
| Framework | PyTorch |
| Dataset | MNIST (60K train / 10K test) |
| Loss Function | CrossEntropyLoss |
| Optimizer | Adam (lr=0.001) |
| Batch Size | 64 |
| Epochs | 10 |
| Normalization | Mean=0.1307, Std=0.3081 |

## 📁 Folder Structure

```
task4_neural_network/
├── task4.ipynb        ← Main Jupyter Notebook
├── app.py             ← Streamlit interactive app
├── requirements.txt   ← Python dependencies
├── README.md          ← This file
└── mnist_model.pth    ← Saved model (generated after running notebook)
```

> **Note:** `mnist_model.pth` is created when you run the notebook. It's used by Task 5.

## 🔍 What's Covered in the Notebook

1. **Data Preparation:**
   - Download MNIST via `torchvision.datasets.MNIST`
   - Normalize with global MNIST mean/std
   - Create `DataLoader` for batched training
2. **Sample Visualization** — Display 16 sample MNIST images
3. **Model Architecture** — Define `MNISTNet` using `nn.Module`
4. **Loss & Optimizer** — `CrossEntropyLoss` + `Adam`
5. **Training Loop** — 10 epochs with per-epoch loss and accuracy tracking
6. **Training Curves** — Plot train vs validation loss and accuracy
7. **Evaluation:**
   - Final accuracy on test set
   - Classification report
   - Confusion matrix heatmap
8. **Model Saving** — `torch.save()` to `mnist_model.pth`

## 📊 Results

| Metric | Value |
|--------|-------|
| **Test Accuracy** | ~97–98% |
| **Final Train Loss** | ~0.05–0.08 |
| **Final Val Loss** | ~0.07–0.10 |
| **Common Mistakes** | 4↔9, 3↔5, 7↔1 |

## 🚀 Setup & Usage

### Install Dependencies

```bash
pip install -r requirements.txt
```

> **PyTorch Install:** If `torch` is not found, install from [pytorch.org](https://pytorch.org/get-started/locally/) with the correct CUDA/CPU version:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> ```

### Run the Jupyter Notebook

```bash
jupyter notebook task4.ipynb
```

This will:
1. Train the model for 10 epochs (~2–5 min on CPU)
2. Display training curves and confusion matrix
3. Save `mnist_model.pth` in the current folder

### Run the Streamlit App

```bash
streamlit run app.py
```

The Streamlit app features:
- Upload a handwritten digit image (PNG/JPG)
- Get the predicted digit label with confidence
- Confidence bar chart per class

> ⚠️ **Run the notebook first** to generate `mnist_model.pth` before using the app.

## 📦 Dependencies

```
numpy, matplotlib, seaborn, torch, torchvision, scikit-learn, streamlit, Pillow
```

## 📚 References

- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)
- [torchvision.datasets.MNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)
- [Neural Networks — 3Blue1Brown](https://www.youtube.com/watch?v=aircAruvnKk)
