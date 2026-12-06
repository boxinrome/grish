"""Минимизация сферической функции и функции Растригина роем частиц."""

import argparse

import numpy as np


def sphere(points):
    """Вычислить значение функции для каждой строки массива."""
    return np.sum(points**2, axis=-1)


def rastrigin(points):
    # 1 - cos(2πx) = 2 sin²(πx), поэтому около нуля нет вычитания близких чисел.
    return np.sum(points**2 + 20.0 * np.sin(np.pi * points)**2, axis=-1)


def particle_swarm(objective, bounds, *, particles=64, iterations=400, seed=42):
    """Вернуть лучшую точку, её значение и историю глобального лучшего."""
    low, high = np.asarray(bounds, dtype=float).T
    span = high - low
    if particles < 1 or iterations < 1 or np.any(span <= 0):
        raise ValueError("Нужны положительные размеры роя, число шагов и ширина области")

    rng = np.random.default_rng(seed)
    shape = (particles, low.size)
    max_speed = 0.2 * span
    positions = rng.uniform(low, high, size=shape)
    velocities = rng.uniform(-max_speed, max_speed, size=shape)

    personal_best = positions.copy()
    personal_values = objective(personal_best)
    best_index = np.argmin(personal_values)
    global_best = personal_best[best_index].copy()
    history = [personal_values[best_index]]

    for inertia in np.linspace(0.9, 0.4, iterations):
        cognitive = 1.5 * rng.random(shape) * (personal_best - positions)
        social = 1.5 * rng.random(shape) * (global_best - positions)
        velocities = np.clip(inertia * velocities + cognitive + social, -max_speed, max_speed)

        proposed = positions + velocities
        hit_boundary = (proposed < low) | (proposed > high)
        positions = np.clip(proposed, low, high)
        velocities[hit_boundary] = 0.0

        values = objective(positions)
        improved = values < personal_values
        personal_best[improved] = positions[improved]
        personal_values[improved] = values[improved]
        best_index = np.argmin(personal_values)
        global_best = personal_best[best_index].copy()
        history.append(personal_values[best_index])

    return global_best, float(history[-1]), np.array(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="начальное состояние генератора")
    args = parser.parse_args()

    cases = (
        ("Сферическая функция", sphere, [(-5.0, 5.0)] * 2),
        ("Функция Растригина", rastrigin, [(-5.12, 5.12)] * 2),
    )
    for name, objective, bounds in cases:
        point, value, history = particle_swarm(objective, bounds, seed=args.seed)
        print(name)
        print(f"  x = ({point[0]:.8e}, {point[1]:.8e}), f = {value:.8e}")
        print(f"  Ошибка координат: {np.linalg.norm(point):.3e}")
        print(f"  Лучшее начальное значение: {history[0]:.8e}. Шагов: {len(history) - 1}")


if __name__ == "__main__":
    main()
