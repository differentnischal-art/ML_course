# Task 2: Binary Classification with Support Vector Machine (SVM)

## 📌 Overview

This task implements a **Support Vector Machine (SVM)** classifier for binary classification. SVMs are powerful supervised learning models that find the optimal hyperplane to separate classes. We use the Iris dataset filtered to two classes.

## 🤖 Model Details

| Property | Value |
|----------|-------|
| Algorithm | Support Vector Machine (SVM) |
| Kernel | RBF (Radial Basis Function) |
| C | 1.0 (regularization) |
| Gamma | scale |
| Problem Type | Binary Classification |

## 🌸 Dataset

| Property | Value |
|----------|-------|
| Name | Iris Dataset (binary subset) |
| Classes | Setosa (0) vs Versicolor (1) |
| Samples | 100 (50 per class) |
| Features | 4 (sepal length, sepal width, petal length, petal width) |
| Train/Test Split | 80% / 20% |

## 📁 Folder Structure

```
task2_svm/
├── task2.ipynb       ← Main Jupyter Notebook
├── app.py            ← Streamlit interactive app
├── requirements.txt  ← Python dependencies
└── README.md         ← This file
```

## 🔍 What's Covered in the Notebook

1. **Data Preparation** — Load Iris, filter for 2 classes, feature/label extraction
2. **Train-Test Split** — 80/20 stratified split
3. **Feature Scaling** — StandardScaler (critical for SVM performance)
4. **Model Creation** — `sklearn.svm.SVC` with RBF kernel
5. **Training** — `model.fit(X_train, y_train)`
6. **Evaluation:**
   - Accuracy score
   - Classification report (precision, recall, F1)
   - Confusion matrix (with heatmap)
7. **Decision Boundary Visualization** — 2D projection with support vectors highlighted

## 🧠 Why RBF Kernel?

| Kernel | Use Case |
|--------|----------|
| **Linear** | Linearly separable data |
| **Polynomial** | Curved boundaries, moderate complexity |
| **RBF** ✅ | Non-linear boundaries, general-purpose |

RBF kernel maps data into infinite-dimensional space, allowing flexible non-linear boundaries. It's the recommended default for SVM.

## 📊 Results

- **Test Accuracy:** ~100% (Setosa and Versicolor are nearly perfectly separable)
- The decision boundary clearly separates the two classes
- Support vectors lie closest to the decision boundary

## 🚀 Setup & Usage

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Jupyter Notebook

```bash
jupyter notebook task2.ipynb
```

### Run the Streamlit App

```bash
streamlit run app.py
```

The Streamlit app features:
- Live kernel selection (linear, poly, rbf)
- Adjustable C and test split sliders
- Real-time confusion matrix
- Interactive decision boundary visualization

## 📦 Dependencies

```
pandas, numpy, matplotlib, seaborn, scikit-learn, streamlit
```

## 📚 References

- [sklearn SVM Documentation](https://scikit-learn.org/stable/modules/svm.html)
- [SVM Theory — StatQuest](https://www.youtube.com/watch?v=efR1C6CvhmE)
- [Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris)
