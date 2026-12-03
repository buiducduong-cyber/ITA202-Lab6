
# Bài 1: Nhận biết Overfitting và Underfitting
# Sử dụng Polynomial Regression với các bậc khác nhau

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error

sys.stdout.reconfigure(encoding="utf-8")

OUTPUT_DIR = Path(__file__).resolve().parent


# 1. Tao du lieu gia lap tu ham sin co nhieu
def load_data():
    np.random.seed(42)

    X = np.linspace(0, 1, 40).reshape(-1, 1)

    # Ham sin va them nhieu ngau nhien
    y = np.sin(np.pi * X).ravel()
    y += np.random.normal(0, 0.15, size=len(y))

    return X, y


# 2. Xay dung mo hinh Polynomial Regression
def create_model(degree):
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree)),
        ("linear", LinearRegression())
    ])

    return model


# 3. Hien thi bieu do so sanh
def visualize(X_train, X_test, y_train, y_test, models):
    X_plot = np.linspace(0, 1, 300).reshape(-1, 1)

    plt.figure(figsize=(10, 6))

    # Hien thi du lieu Train va Test
    plt.scatter(
        X_train,
        y_train,
        color="blue",
        label="Du lieu Train",
        s=35
    )

    plt.scatter(
        X_test,
        y_test,
        color="black",
        marker="x",
        label="Du lieu Test",
        s=45
    )

    # Ve duong du doan cua tung mo hinh
    for degree, model in models.items():
        y_plot = model.predict(X_plot)

        plt.plot(
            X_plot,
            y_plot,
            label=f"Polynomial bac {degree}",
            linewidth=2
        )

    # Duong sin goc de so sanh
    plt.plot(
        X_plot,
        np.sin(np.pi * X_plot),
        "g--",
        label="Ham sin goc"
    )

    plt.title("So sanh Underfitting va Overfitting")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(alpha=0.3)

    path = OUTPUT_DIR / "overfitting_underfitting.png"

    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    return path


if __name__ == "__main__":

    # 1. Load du lieu
    X, y = load_data()

    print("=== 1. Load du lieu ===")
    print("Kich thuoc X:", X.shape)
    print("Kich thuoc y:", y.shape)

    # 2. Chia Train va Test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42
    )

    print("\n=== 2. Chia du lieu ===")
    print("Train:", X_train.shape)
    print("Test:", X_test.shape)

    # 3. Huan luyen 3 mo hinh voi cac bac khac nhau
    degrees = [1, 4, 15]
    models = {}

    print("\n=== 3. Huan luyen cac mo hinh ===")

    for degree in degrees:

        model = create_model(degree)

        model.fit(X_train, y_train)

        models[degree] = model

        # Du doan tren Train va Test
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        train_mse = mean_squared_error(y_train, y_train_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)

        print(f"\nPolynomial bac {degree}:")
        print(f"Train MSE: {train_mse:.4f}")
        print(f"Test MSE:  {test_mse:.4f}")

    # 4. Truc quan hoa ket qua
    print("\n=== 4. Ve bieu do ===")

    path = visualize(
        X_train,
        X_test,
        y_train,
        y_test,
        models
    )

    print("Da luu bieu do:", path.name)

    # 5. Nhan xet
    print("\n=== 5. Nhan xet ===")

    print("""
    Polynomial bac 1:
    - Underfitting (Bias cao).
    - Mo hinh qua don gian, khong theo sat du lieu.

    Polynomial bac 4:
    - Good Fit.
    - Mo hinh mo ta duoc xu huong chinh cua du lieu.

    Polynomial bac 15:
    - Overfitting (Variance cao).
    - Mo hinh qua phuc tap, co the hoc ca nhieu trong du lieu.
    """)

    print("\n=== HOAN THANH BAI 1 ===")
