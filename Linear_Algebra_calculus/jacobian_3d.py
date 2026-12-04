import numpy as np


def print_function_definitions() -> None:
    print("Function definitions f(x) = [f1(x), f2(x), f3(x)]^T:")
    print("  f1(x) = x1^2 + x2^2 + x3^2")
    print("  f2(x) = x1 + x2 + x3")
    print("  f3(x) = 2*x1 + 2*x2 + 2*x3")
    print()


def f(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    assert x.shape == (3,), f"Expected input vector of shape (3,), got {x.shape}"
    x1, x2, x3 = x

    f1 = x1**2 + x2**2 + x3**2
    f2 = x1 + x2 + x3
    f3 = 2.0 * x1 + 2.0 * x2 + 2.0 * x3
    return np.array([f1, f2, f3], dtype=float)


def jacobian_analytical(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    assert x.shape == (3,), f"Expected input vector of shape (3,), got {x.shape}"
    x1, x2, x3 = x

    return np.array([
        [2.0 * x1, 2.0 * x2, 2.0 * x3],
        [1.0,      1.0,      1.0],
        [2.0,      2.0,      2.0],
    ], dtype=float)


def jacobian_numerical(func, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    f0 = func(x)
    m, n = len(f0), len(x)
    J = np.zeros((m, n), dtype=float)

    for j in range(n):
        step = np.zeros(n, dtype=float)
        step[j] = eps
        J[:, j] = (func(x + step) - func(x - step)) / (2.0 * eps)
    return J


if __name__ == "__main__":
    print_function_definitions()

    # Input vector of size 3 (change values to test any point)
    x = np.array([2.0, 3.0, -1.0], dtype=float)

    fx = f(x)
    J_ana = jacobian_analytical(x)
    J_num = jacobian_numerical(f, x)

    print("Input vector x (shape", x.shape, "):", x)
    print("\nFunction output f(x):", fx)
    print("\nDerivative (Jacobian) matrix J_f(x) at x:")
    print(J_ana)
    print("\nNumerical finite-difference check max error:", np.max(np.abs(J_ana - J_num)))