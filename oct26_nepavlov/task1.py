"""Минимизация квадратичной функции методом Флетчера–Ривса."""

import argparse

import numpy as np


HESSIAN = np.array([[20.0, -10.0], [-10.0, 6.0]])
EXACT_MINIMUM = np.array([-0.6, -1.0])


def f(x):
    x1, x2 = x
    return 10.0 * x1**2 + 3.0 * x2**2 - 10.0 * x1 * x2 + 2.0 * x1


def grad_f(x):
    return HESSIAN @ x + np.array([2.0, 0.0])


def fletcher_reeves(x0, tol=1e-7, max_iter=20):
    """Вернуть точку, значение функции и последовательность приближений."""
    x = np.asarray(x0, dtype=float)
    gradient = grad_f(x)
    direction = -gradient
    trajectory = [x]

    for _ in range(max_iter):
        gradient_squared = gradient @ gradient
        if gradient_squared <= tol**2:
            break

        # Вдоль направления функция квадратична, и её минимум известен точно.
        alpha = -(gradient @ direction) / (direction @ HESSIAN @ direction)
        x = x + alpha * direction
        trajectory.append(x)

        next_gradient = grad_f(x)
        beta = (next_gradient @ next_gradient) / gradient_squared
        direction = -next_gradient + beta * direction
        gradient = next_gradient

    return x, f(x), np.array(trajectory)


def plot_trajectory(trajectory):
    import matplotlib.pyplot as plt

    x1, x2 = np.meshgrid(np.linspace(-1.2, 0.4, 400), np.linspace(-1.6, 0.4, 400))
    _, axes = plt.subplots(figsize=(8, 6), layout="tight")
    contours = axes.contour(x1, x2, f((x1, x2)), levels=25, cmap="viridis")
    axes.clabel(contours, fontsize=8)
    axes.plot(*trajectory.T, "r-o", label="Итерации")
    axes.plot(*trajectory[0], "bs", label="Старт")
    axes.plot(*EXACT_MINIMUM, "g*", markersize=12, label="Точный минимум")
    axes.set(title="Метод Флетчера–Ривса", xlabel="$x_1$", ylabel="$x_2$")
    axes.legend()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="показать траекторию")
    args = parser.parse_args()

    point, value, trajectory = fletcher_reeves((0.0, 0.0))
    print(f"{'Шаг':>3}  {'x1':>12}  {'x2':>12}  {'f(x)':>12}  {'||∇f||':>12}")
    for step, x in enumerate(trajectory):
        print(f"{step:3d}  {x[0]:12.8f}  {x[1]:12.8f}  {f(x):12.8f}  "
              f"{np.linalg.norm(grad_f(x)):12.3e}")
    print(f"Минимум: ({point[0]:.10f}, {point[1]:.10f}), f = {value:.10f}")
    print(f"Ошибка координат: {np.linalg.norm(point - EXACT_MINIMUM):.3e}")

    if args.plot:
        plot_trajectory(trajectory)


if __name__ == "__main__":
    main()
