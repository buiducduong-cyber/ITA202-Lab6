
# Bài 2: Đánh giá mô hình với Cross-Validation
# Sử dụng Decision Tree và 5-Fold Cross Validation

import sys

import numpy as np

from sklearn.datasets import load_digits
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

sys.stdout.reconfigure(encoding="utf-8")


# 1. Load du lieu Digits
def load_data():
    digits = load_digits()

    X = digits.data
    y = digits.target

    return X, y


# 2. Danh gia mo hinh bang Cross-Validation
def evaluate_model(X, y):

    # Khoi tao mo hinh Decision Tree
    model = DecisionTreeClassifier(random_state=42)

    # Su dung Cross-Validation voi k = 5
    scores = cross_val_score(
        model,
        X,
        y,
        cv=5,
        scoring="accuracy"
    )

    return scores


if __name__ == "__main__":

    # 1. Load du lieu
    X, y = load_data()

    print("=== 1. Load du lieu Digits ===")
    print("Kich thuoc X:", X.shape)
    print("Kich thuoc y:", y.shape)
    print("So lop:", len(np.unique(y)))

    # 2. Danh gia mo hinh
    scores = evaluate_model(X, y)

    print("\n=== 2. Ket qua Cross-Validation ===")

    # In Accuracy cua 5 lan chay
    for i, score in enumerate(scores, start=1):
        print(f"Lan {i}: Accuracy = {score:.4f}")

    # 3. Tinh Accuracy trung binh
    mean_accuracy = np.mean(scores)

    print("\n=== 3. Ket qua trung binh ===")
    print(f"Accuracy trung binh: {mean_accuracy:.4f}")
    print(f"Accuracy (%): {mean_accuracy * 100:.2f}%")

    # 4. Nhan xet
    print("\n=== 4. Nhan xet ===")
    print("""
    Cross-Validation chia du lieu thanh 5 phan.

    Moi lan:
    - Su dung 4 phan de huan luyen.
    - Su dung 1 phan de kiem tra.

    Sau 5 lan, moi phan deu duoc dung lam tap kiem tra
    mot lan.

    Accuracy trung binh giup danh gia kha nang
    tong quat hoa cua mo hinh Decision Tree.
    """)

    print("\n=== HOAN THANH BAI 2 ===")
