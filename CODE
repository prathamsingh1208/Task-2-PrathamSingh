# DecodeLabs AI Internship - Project 2
# Data Classification using KNN on the Iris dataset

import matplotlib
matplotlib.use("Agg")  # lets the plot be saved without opening a window
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

# ---------- Step 1: load the data ----------
iris = load_iris()
X = iris.data      # 4 measurements of each flower
y = iris.target    # 0 = setosa, 1 = versicolor, 2 = virginica
names = [str(n) for n in iris.target_names]

print("Total samples:", len(X))
print("Features:", iris.feature_names)
print("Classes:", names)

# ---------- Step 2: train / test split (80 / 20) ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ---------- Step 3: scaling ----------
# KNN works on distance so all features should be on the same scale.
# The scaler learns only from training data so the test data stays unseen.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------- Step 4: choose k ----------
# I check some odd values of k with cross validation on the training data.
print("\nChecking different values of k:")
best_k = 1
best_score = 0
for k in range(1, 16, 2):
    score = cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train, y_train, cv=5).mean()
    print("  k =", k, "-> accuracy", round(score, 3))
    if score >= best_score:   # on a tie the bigger k wins (k=1 overfits)
        best_score = score
        best_k = k
print("Selected k =", best_k)

# ---------- Step 5: train the model ----------
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train, y_train)

# ---------- Step 6: test the model ----------
predictions = model.predict(X_test)

print("\nAccuracy:", round(accuracy_score(y_test, predictions), 3))
print("F1 score:", round(f1_score(y_test, predictions, average="macro"), 3))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, predictions))
print("\nClassification report:")
print(classification_report(y_test, predictions, target_names=names))

# ---------- Step 7: save the confusion matrix picture ----------
ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=names)
plt.title("Confusion Matrix (KNN, k=" + str(best_k) + ")")
plt.savefig("confusion_matrix.png", dpi=120, bbox_inches="tight")

# ---------- Step 8: predict a new flower ----------
flower = [[6.3, 2.9, 5.6, 1.8]]   # sepal length, sepal width, petal length, petal width
flower = scaler.transform(flower)
print("Prediction for the new flower:", names[model.predict(flower)[0]])
