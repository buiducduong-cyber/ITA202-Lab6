
# Bài 3: Tinh chỉnh siêu tham số (Tuning) với Grid Search
# Su dung KNN va GridSearchCV tren tap breast_cancer

import sys

from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

sys.stdout.reconfigure(encoding="utf-8")


# 1. Load du lieu breast_cancer
def load_data():
    cancer = load_breast_cancer()

    X = cancer.data
    y = cancer.target

    return X, y


# 2. Tinh chinh tham so bang GridSearchCV
def tuning_model(X, y):

    # Tao Pipeline gom chuan hoa va KNN
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier())
    ])

    # Cau hinh cac tham so can tinh chinh
    param_grid = {
        "knn__n_neighbors": range(1, 21),
        "knn__weights": ["uniform", "distance"]
    }

    # Khoi tao GridSearchCV voi k = 5
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    # Huan luyen va tim bo tham so tot nhat
    grid_search.fit(X, y)

    return grid_search


if __name__ == "__main__":

    # 1. Load du lieu
    X, y = load_data()

    print("=== 1. Load du lieu breast_cancer ===")
    print("Kich thuoc X:", X.shape)
    print("Kich thuoc y:", y.shape)

    # 2. Thuc hien Grid Search
    print("\n=== 2. Tinh chinh tham so Grid Search ===")
    print("Dang tim kiem bo tham so tot nhat...")

    grid_search = tuning_model(X, y)

    # 3. In bo tham so tot nhat
    print("\n=== 3. Best Parameters ===")
    print(grid_search.best_params_)

    # 4. In do chinh xac cao nhat
    print("\n=== 4. Best Score ===")
    print(f"Best Accuracy: {grid_search.best_score_:.4f}")
    print(f"Best Accuracy (%): {grid_search.best_score_ * 100:.2f}%")

    # 5. In mot so ket qua thu nghiem
    print("\n=== 5. Thong tin Grid Search ===")
    print("So bo tham so da thu:",
          len(grid_search.cv_results_["params"]))

    print("So lan Cross-Validation:",
          grid_search.n_splits_)

    print("\n=== HOAN THANH BAI 3 ===")
