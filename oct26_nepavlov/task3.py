"""Минимизация функции Розенброка методом Нелдера–Мида."""

import numpy as np


def rosenbrock(point):
    x1, x2 = point
    return (1.0 - x1)**2 + 100.0 * (x2 - x1**2)**2


def nelder_mead(objective, x0, *, step=0.5, x_tol=1e-8, f_tol=1e-12, max_iter=1000):
    """Вернуть лучшую точку, её значение, число шагов и признак сходимости."""
    x0 = np.asarray(x0, dtype=float)
    if step <= 0 or x_tol <= 0 or f_tol <= 0 or max_iter < 0:
        raise ValueError("Нужны положительные шаг и допуски и неотрицательный лимит")

    vertices = np.vstack((x0, x0 + step * np.eye(x0.size)))
    simplex = [(objective(vertex), vertex) for vertex in vertices]

    for iteration in range(max_iter + 1):
        simplex.sort(key=lambda item: item[0])
        best_value, best = simplex[0]
        worst_value, worst = simplex[-1]
        radius = max(np.linalg.norm(vertex - best) for _, vertex in simplex)
        converged = radius <= x_tol and worst_value - best_value <= f_tol
        if converged or iteration == max_iter:
            return best, best_value, iteration, converged

        centroid = np.mean([vertex for _, vertex in simplex[:-1]], axis=0)
        reflected = centroid + (centroid - worst)
        reflected_value = objective(reflected)

        if reflected_value < best_value:
            expanded = centroid + 2.0 * (reflected - centroid)
            expanded_value = objective(expanded)
            if expanded_value < reflected_value:
                simplex[-1] = (expanded_value, expanded)
            else:
                simplex[-1] = (reflected_value, reflected)
            continue

        second_worst_value = simplex[-2][0]
        if reflected_value < second_worst_value:
            simplex[-1] = (reflected_value, reflected)
            continue

        if reflected_value < worst_value:
            contracted = centroid + 0.5 * (reflected - centroid)
            contracted_value = objective(contracted)
            accept_contraction = contracted_value <= reflected_value
        else:
            contracted = centroid + 0.5 * (worst - centroid)
            contracted_value = objective(contracted)
            accept_contraction = contracted_value < worst_value

        if accept_contraction:
            simplex[-1] = (contracted_value, contracted)
        else:
            # При стягивании лучшая вершина остаётся на месте.
            shrunk = [best + 0.5 * (vertex - best) for _, vertex in simplex[1:]]
            simplex[1:] = [(objective(vertex), vertex) for vertex in shrunk]


def main():
    start = (-1.2, 1.0)
    point, value, iterations, converged = nelder_mead(rosenbrock, start)
    print(f"Начальная точка: {start}")
    print(f"x = ({point[0]:.10f}, {point[1]:.10f}), f = {value:.8e}")
    print(f"Ошибка координат: {np.linalg.norm(point - np.ones(2)):.3e}")
    print(f"Шагов: {iterations}. Критерий остановки выполнен: {'да' if converged else 'нет'}")


if __name__ == "__main__":
    main()
