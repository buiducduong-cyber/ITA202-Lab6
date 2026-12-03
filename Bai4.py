
# Bài 4: Chương trình hoàn chỉnh - Xây dựng và tối ưu mô hình
#
# Quy trình:
# Load -> Split -> Scaling -> GridSearchCV -> Train -> Evaluate
#
# Su dung:
# - Dataset: Wine
# - StandardScaler
# - SVC (Support Vector Classifier)
# - GridSearchCV
# - Classification Report

import sys
from pathlib import Path

import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

sys.stdout.reconfigure(encoding="utf-8")

OUTPUT_DIR = Path(__file__).resolve().parent


# 1. Load du lieu
def load_data():
    """Tai tap du lieu Wine tu sklearn.datasets."""
    wine = load_wine()

    X = wine.data
    y = wine.target
    feature_names = wine.feature_names
    target_names = wine.target_names

    return X, y, feature_names, target_names


# 2. Tien xu ly va chia du lieu
def preprocess(X, y):
    """
    Chia du lieu thanh Train va Test.
    StandardScaler duoc dat trong Pipeline de tranh ro ri du lieu.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


# 3. Tim tham so tot nhat bang GridSearchCV
def optimize_model(X_train, y_train):

    # Tao Pipeline gom StandardScaler va SVC
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC())
    ])

    # Cau hinh cac tham so can tim kiem
    param_grid = {
        "svc__C": [0.1, 1, 10, 100],
        "svc__kernel": ["linear", "rbf", "poly"],
        "svc__gamma": ["scale", "auto"]
    }

    # Khoi tao GridSearchCV voi 5-Fold Cross Validation
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1
    )

    # Huan luyen va tim bo tham so tot nhat
    grid_search.fit(X_train, y_train)

    return grid_search


# 4. Danh gia mo hinh tren tap Test
def evaluate_model(model, X_test, y_test, target_names):

    # Du doan ket qua
    y_pred = model.predict(X_test)

    # Tinh Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("\n=== KET QUA DANH GIA ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Accuracy (%): {accuracy * 100:.2f}%")

    # In bao cao phan loai
    print("\n=== CLASSIFICATION REPORT ===")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=target_names,
            zero_division=0
        )
    )

    return y_pred, accuracy


if __name__ == "__main__":

    # 1. Load du lieu
    X, y, feature_names, target_names = load_data()

    print("========== 1. LOAD DU LIEU ==========")
    print("Kich thuoc X:", X.shape)
    print("Kich thuoc y:", y.shape)
    print("So dac trung:", len(feature_names))
    print("Ten dac trung:", feature_names)
    print("Cac lop:", target_names)

    # 2. Chia du lieu Train/Test
    X_train, X_test, y_train, y_test = preprocess(X, y)

    print("\n========== 2. CHIA DU LIEU ==========")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    # 3. Tim tham so tot nhat
    print("\n========== 3. GRID SEARCH ==========")
    print("Dang tim kiem tham so tot nhat...")

    grid_search = optimize_model(X_train, y_train)

    print("\n========== 4. KET QUA TOI UU ==========")

    print("Best Parameters:")
    print(grid_search.best_params_)

    print(f"\nBest Cross-Validation Score: {grid_search.best_score_:.4f}")
    print(f"Best Accuracy: {grid_search.best_score_ * 100:.2f}%")

    # GridSearchCV mac dinh refit mo hinh tot nhat
    # bang toan bo tap Train.

    best_model = grid_search.best_estimator_

    print("\nMo hinh tot nhat da duoc huan luyen lai tren toan bo Train.")

    # 5. Danh gia tren tap Test
    print("\n========== 5. EVALUATE TEST SET ==========")

    y_pred, accuracy = evaluate_model(
        best_model,
        X_test,
        y_test,
        target_names
    )

    # 6. Tong ket
    print("\n========== 6. TONG KET ==========")
    print("Mo hinh: SVC")
    print("Bo tham so tot nhat:", grid_search.best_params_)
    print(f"CV Accuracy: {grid_search.best_score_ * 100:.2f}%")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\n========== HOAN THANH BAI 4 ==========")
