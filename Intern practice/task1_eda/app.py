import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Task 1: EDA — Iris Dataset", page_icon="🌸", layout="wide")
st.title("🌸 Task 1: Exploratory Data Analysis — Iris Dataset")
st.markdown("Explore the classic Iris dataset interactively.")

# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return df, iris

df, iris = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Controls")
selected_species = st.sidebar.multiselect(
    "Filter by Species", options=iris.target_names.tolist(),
    default=iris.target_names.tolist()
)
filtered_df = df[df["species"].isin(selected_species)]

# ── Dataset Overview ──────────────────────────────────────────────────────────
st.subheader("📋 Dataset Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Total Samples", len(filtered_df))
col2.metric("Features", len(iris.feature_names))
col3.metric("Species", filtered_df["species"].nunique())

with st.expander("📊 View Raw Data"):
    st.dataframe(filtered_df, use_container_width=True)

# ── Summary Stats ─────────────────────────────────────────────────────────────
st.subheader("📈 Summary Statistics")
st.dataframe(filtered_df.describe().round(3), use_container_width=True)

st.subheader("📊 Mean by Species")
st.dataframe(filtered_df.groupby("species").mean().round(3), use_container_width=True)

# ── Histogram ─────────────────────────────────────────────────────────────────
st.subheader("📉 Feature Distribution")
feat = st.selectbox("Select Feature", iris.feature_names)
fig, ax = plt.subplots(figsize=(8, 4))
colors = ["#2ecc71", "#3498db", "#e74c3c"]
for species, color in zip(iris.target_names, colors):
    subset = filtered_df[filtered_df["species"] == species]
    ax.hist(subset[feat], alpha=0.65, label=species, color=color, bins=15, edgecolor="white")
ax.set_xlabel(feat)
ax.set_ylabel("Frequency")
ax.set_title(f"Distribution of {feat}")
ax.legend()
st.pyplot(fig)
plt.close()

# ── Scatter Plot ──────────────────────────────────────────────────────────────
st.subheader("🔵 Scatter Plot")
col_a, col_b = st.columns(2)
x_feat = col_a.selectbox("X-axis", iris.feature_names, index=0)
y_feat = col_b.selectbox("Y-axis", iris.feature_names, index=2)

fig2, ax2 = plt.subplots(figsize=(8, 5))
for species, color in zip(iris.target_names, colors):
    subset = filtered_df[filtered_df["species"] == species]
    ax2.scatter(subset[x_feat], subset[y_feat], label=species, color=color, alpha=0.75, s=60)
ax2.set_xlabel(x_feat)
ax2.set_ylabel(y_feat)
ax2.set_title(f"{x_feat} vs {y_feat}")
ax2.legend()
st.pyplot(fig2)
plt.close()

# ── Correlation Heatmap ───────────────────────────────────────────────────────
st.subheader("🌡️ Correlation Heatmap")
fig3, ax3 = plt.subplots(figsize=(7, 5))
corr = filtered_df.drop("species", axis=1).corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", mask=mask,
            linewidths=0.5, ax=ax3)
ax3.set_title("Feature Correlation Heatmap")
st.pyplot(fig3)
plt.close()

st.markdown("---")
st.caption("Task 1 | ML Internship | EDA on Iris Dataset")
