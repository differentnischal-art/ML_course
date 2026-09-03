import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Task 2: SVM Classifier", page_icon="🤖", layout="wide")
st.title("🤖 Task 2: Binary Classification with SVM")
st.markdown("Train a Support Vector Machine on the Iris dataset (Setosa vs Versicolor).")

# ── Sidebar Controls ──────────────────────────────────────────────────────────
st.sidebar.header("⚙️ SVM Hyperparameters")
kernel = st.sidebar.selectbox("Kernel", ["rbf", "linear", "poly"], index=0)
C      = st.sidebar.slider("C (Regularization)", 0.01, 10.0, 1.0, 0.01)
gamma  = st.sidebar.selectbox("Gamma", ["scale", "auto"], index=0)
test_size = st.sidebar.slider("Test Split (%)", 10, 40, 20) / 100

# ── Load and Prepare Data ─────────────────────────────────────────────────────
@st.cache_data
def get_data():
    iris = load_iris()
    import pandas as pd
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    df = df[df["target"] != 2].reset_index(drop=True)
    X = df[iris.feature_names].values
    y = df["target"].values
    return X, y, iris.feature_names

X, y, feature_names = get_data()

# ── Train Model ───────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = SVC(kernel=kernel, C=C, gamma=gamma, random_state=42)
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

# ── Metrics ───────────────────────────────────────────────────────────────────
acc = accuracy_score(y_test, y_pred) * 100
st.subheader("📊 Model Performance")
col1, col2, col3 = st.columns(3)
col1.metric("Test Accuracy", f"{acc:.2f}%")
col2.metric("Kernel", kernel.upper())
col3.metric("Support Vectors", sum(model.n_support_))

# ── Classification Report ─────────────────────────────────────────────────────
with st.expander("📋 Full Classification Report"):
    report = classification_report(y_test, y_pred,
                                   target_names=["Setosa", "Versicolor"])
    st.text(report)

# ── Confusion Matrix ──────────────────────────────────────────────────────────
st.subheader("🗂️ Confusion Matrix")
fig, ax = plt.subplots(figsize=(5, 4))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Setosa", "Versicolor"],
            yticklabels=["Setosa", "Versicolor"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"Confusion Matrix ({kernel.upper()} kernel)")
st.pyplot(fig)
plt.close()

# ── Decision Boundary (2D) ────────────────────────────────────────────────────
st.subheader("🗺️ Decision Boundary (2D Projection)")
X2 = X[:, :2]
X2_train, X2_test, y2_train, _ = train_test_split(
    X2, y, test_size=test_size, random_state=42, stratify=y)
scaler2 = StandardScaler()
X2_train_s = scaler2.fit_transform(X2_train)
X2_test_s  = scaler2.transform(X2_test)
svm2d = SVC(kernel=kernel, C=C, gamma=gamma, random_state=42)
svm2d.fit(X2_train_s, y2_train)

h = 0.05
x_min, x_max = X2_train_s[:, 0].min() - 1, X2_train_s[:, 0].max() + 1
y_min, y_max = X2_train_s[:, 1].min() - 1, X2_train_s[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = svm2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

fig2, ax2 = plt.subplots(figsize=(8, 5))
ax2.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlGn)
colors = ["#e74c3c", "#2ecc71"]
for cls, color, label in zip([0, 1], colors, ["Setosa", "Versicolor"]):
    mask = y2_train == cls
    ax2.scatter(X2_train_s[mask, 0], X2_train_s[mask, 1],
               c=color, label=label, s=60, edgecolors="k", lw=0.5)
ax2.scatter(svm2d.support_vectors_[:, 0], svm2d.support_vectors_[:, 1],
           s=200, facecolors="none", edgecolors="black", lw=1.5,
           label="Support Vectors")
ax2.set_xlabel("Sepal Length (scaled)")
ax2.set_ylabel("Sepal Width (scaled)")
ax2.set_title(f"SVM Decision Boundary ({kernel.upper()} kernel, C={C})")
ax2.legend()
st.pyplot(fig2)
plt.close()

st.markdown("---")
st.caption("Task 2 | ML Internship | SVM Binary Classification")
