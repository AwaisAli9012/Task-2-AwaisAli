"""
Project 2: Data Classification Using AI
DecodeLabs Internship - Batch 2026
Author: Awais Ali

Pipeline: Iris Dataset → Feature Scaling → KNN Algorithm
         → Confusion Matrix → F1 Score
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, f1_score,
                             classification_report, accuracy_score)

# ─────────────────────────────────────────────
# STEP 1: INPUT — Load & Understand the Dataset
# ─────────────────────────────────────────────
print("=" * 55)
print("   🌸 IRIS DATA CLASSIFICATION — DecodeLabs")
print("=" * 55)

iris = load_iris()
X = iris.data        # Features: sepal/petal length & width
y = iris.target      # Labels: 0=Setosa, 1=Versicolor, 2=Virginica

print(f"\n📊 Dataset Info:")
print(f"   Total Samples  : {X.shape[0]}")
print(f"   Features       : {X.shape[1]} (sepal_length, sepal_width, petal_length, petal_width)")
print(f"   Classes        : {iris.target_names.tolist()}")

# ─────────────────────────────────────────────
# STEP 2: Feature Scaling (Gatekeeper Rule)
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"\n✅ Feature Scaling: StandardScaler applied (Mean=0, Variance=1)")

# ─────────────────────────────────────────────
# STEP 3: PROCESS — Train/Test Split (80/20)
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, shuffle=True
)
print(f"\n✅ Train/Test Split:")
print(f"   Training Set   : {len(X_train)} samples (80%)")
print(f"   Testing Set    : {len(X_test)} samples (20%)")

# ─────────────────────────────────────────────
# STEP 4: KNN Algorithm (K=5)
# ─────────────────────────────────────────────
model = KNeighborsClassifier(n_neighbors=5)   # Instantiate
model.fit(X_train, y_train)                    # Fit (memorize)
predictions = model.predict(X_test)            # Predict (apply)
print(f"\n✅ KNN Model trained with K=5")

# ─────────────────────────────────────────────
# STEP 5: OUTPUT — Confusion Matrix & F1 Score
# ─────────────────────────────────────────────
cm = confusion_matrix(y_test, predictions)
f1 = f1_score(y_test, predictions, average='weighted')
acc = accuracy_score(y_test, predictions)

print("\n" + "=" * 55)
print("         📋 OUTPUT VALIDATION RESULTS")
print("=" * 55)

print(f"\n🎯 Accuracy  : {acc * 100:.2f}%")
print(f"🎯 F1 Score  : {f1:.4f}")

print(f"\n📊 Confusion Matrix:")
print(f"   (Rows=Actual, Columns=Predicted)\n")
classes = iris.target_names
header = "         " + "  ".join(f"{c[:8]:>8}" for c in classes)
print(header)
for i, row in enumerate(cm):
    row_str = "  ".join(f"{val:>8}" for val in row)
    print(f"   {classes[i][:8]:>8}  {row_str}")

print(f"\n📋 Classification Report:")
print(classification_report(y_test, predictions,
                             target_names=iris.target_names))

# ─────────────────────────────────────────────
# BONUS: Predict a new flower
# ─────────────────────────────────────────────
print("=" * 55)
print("         🌺 PREDICT A NEW FLOWER")
print("=" * 55)
sample = [[5.1, 3.5, 1.4, 0.2]]  # Example: Setosa
sample_scaled = scaler.transform(sample)
result = model.predict(sample_scaled)
print(f"\n   Input  : sepal=5.1x3.5cm, petal=1.4x0.2cm")
print(f"   Result : {iris.target_names[result[0]].upper()} 🌸")
print("\n" + "=" * 55)
print("  Built with KNN + Scikit-Learn | DecodeLabs")
print("=" * 55)
