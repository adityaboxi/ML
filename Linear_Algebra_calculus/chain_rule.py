def g1(x1: float, x2: float) -> float:
    return x1 + 2.0 * x2


def g2(x1: float, x2: float) -> float:
    return 3.0 * x1 - x2


def g(x1: float, x2: float) -> tuple[float, float]:
    return g1(x1, x2), g2(x1, x2)


def f1(u1: float, u2: float) -> float:
    return u1**2 + u2


def f2(u1: float, u2: float) -> float:
    return u1 * u2


def f(u1: float, u2: float) -> tuple[float, float]:
    return f1(u1, u2), f2(u1, u2)


def f_of_g(x1: float, x2: float) -> tuple[float, float]:
    u1, u2 = g(x1, x2)
    return f(u1, u2)


x1, x2 = 1.0, 2.0
u1, u2 = g(x1, x2)
y1, y2 = f_of_g(x1, x2)

print("Input (x1, x2):", (x1, x2))
print("Middle (u1, u2) = g(x1, x2):", (u1, u2))
print("Output (y1, y2) = f(g(x1, x2)):", (y1, y2))