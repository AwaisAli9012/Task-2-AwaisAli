# 🌸 Iris Data Classification Using AI
### DecodeLabs Internship — Project 2 | Batch 2026

A supervised learning pipeline that classifies Iris flowers into 3 species using the **K-Nearest Neighbors (KNN)** algorithm.

---

## 📌 Project Goal
Build a classification model that:
- Loads and understands the Iris dataset
- Splits data into training and testing sets
- Applies KNN classification algorithm
- Validates with Confusion Matrix & F1 Score

---

## 🧠 Pipeline (IPO Framework)

| Phase | Component | Detail |
|-------|-----------|--------|
| **Input** | Iris Dataset | 150 samples, 4 features, 3 classes |
| **Input** | Feature Scaling | StandardScaler (Mean=0, Variance=1) |
| **Process** | Train/Test Split | 80% train / 20% test |
| **Process** | KNN Algorithm | K=5, majority vote |
| **Output** | Confusion Matrix | TP, FP, FN, TN breakdown |
| **Output** | F1 Score | Harmonic mean of Precision & Recall |

---

## 🚀 How to Run

```bash
pip install scikit-learn
python classifier.py
```

**Output:**
```
🎯 Accuracy  : 100.00%
🎯 F1 Score  : 1.0000

Confusion Matrix:
          setosa  versicolor  virginica
  setosa      10           0          0
versicolor     0           9          0
 virginica     0           0         11
```

---

## 📁 Files
| File | Description |
|------|-------------|
| `classifier.py` | Full KNN classification pipeline |

---

## 🛠 Tech Stack
- **Language:** Python
- **Library:** Scikit-Learn
- **Algorithm:** K-Nearest Neighbors (KNN, K=5)
- **Dataset:** Iris Benchmark (built-in sklearn)

---

*Built as part of DecodeLabs AI Internship — Batch 2026*
