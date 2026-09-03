# Task 1: Load and Explore a Dataset (EDA)

## 📌 Overview

This task demonstrates **Exploratory Data Analysis (EDA)** on the classic **Iris Dataset**. As a Machine Learning intern, the goal is to load a real-world dataset, understand its structure, calculate summary statistics, and create meaningful visualizations.

## 🌸 Dataset

| Property | Value |
|----------|-------|
| Name | Iris Dataset |
| Source | `sklearn.datasets.load_iris()` |
| Samples | 150 |
| Features | 4 (sepal length, sepal width, petal length, petal width — all in cm) |
| Classes | 3 (Setosa, Versicolor, Virginica) |
| Missing Values | None |

The Iris dataset was introduced by British statistician Ronald Fisher in 1936 and is one of the most widely used datasets in machine learning.

## 📁 Folder Structure

```
task1_eda/
├── task1.ipynb       ← Main Jupyter Notebook (EDA)
├── app.py            ← Streamlit interactive app
├── requirements.txt  ← Python dependencies
└── README.md         ← This file
```

## 🔍 What's Covered in the Notebook

1. **Data Loading** — Loading via `sklearn`, building a pandas DataFrame
2. **Dataset Overview** — Shape, dtypes, first rows, missing value check
3. **Summary Statistics** — Mean, median, std, min, max per feature + per species
4. **Visualizations:**
   - Histograms per feature, color-coded by species
   - Scatter plot (Sepal Length vs Petal Length)
   - Pairplot of all pairwise feature relationships
   - Correlation heatmap
5. **Key Observations** — Documented findings summarized in a table

## 📊 Key Findings

- **Setosa** is clearly linearly separable from the other two species
- **Petal features** are more discriminative than sepal features
- High correlation between petal length and petal width (r = 0.96)
- The dataset is perfectly balanced (50 samples per class)

## 🚀 Setup & Usage

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Jupyter Notebook

```bash
jupyter notebook task1.ipynb
```

### Run the Streamlit App

```bash
streamlit run app.py
```

The Streamlit app features:
- Filter data by species
- Interactive scatter plot (choose any two features)
- Feature distribution histogram
- Correlation heatmap
- Summary statistics table

## 📦 Dependencies

```
pandas, numpy, matplotlib, seaborn, scikit-learn, streamlit
```

## 📚 References

- [UCI Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris)
- [sklearn Iris documentation](https://scikit-learn.org/stable/auto_examples/datasets/plot_iris_dataset.html)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Seaborn Documentation](https://seaborn.pydata.org/)
