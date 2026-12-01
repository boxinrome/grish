import numpy as np


A2 = np.array([
    [11, 2, 3, 1, 4],
    [2, 9, 3, 5, 2],
    [3, 3, 15, 4, 3],
    [1, 5, 4, 12, 4],
    [4, 2, 3, 4, 17],
], dtype=float)


def inverse_iteration(matrix, initial, tol=1e-12, max_steps=1000):
    vector = np.array(initial, dtype=float)
    vector /= np.linalg.norm(vector)

    for step in range(1, max_steps + 1):
        solution = np.linalg.solve(matrix, vector)
        vector = solution / np.linalg.norm(solution)
        product = matrix @ vector
        value = float(vector @ product)
        residual = np.linalg.norm(product - value * vector)
        if residual <= tol:
            return value, vector, step

    raise RuntimeError("Обратные итерации не достигли заданной точности")


def main():
    np.set_printoptions(precision=10, suppress=True)
    value, vector, steps = inverse_iteration(A2, [0, 1, 0, 0, 0])
    residual = np.linalg.norm(A2 @ vector - value * vector)
    print(f"Задача 2. Обратных итераций: {steps}")
    print(f"λ_min = {value:.10f}, x = {vector}, невязка = {residual:.2e}")


if __name__ == "__main__":
    main()
