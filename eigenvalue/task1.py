import numpy as np


A1 = np.array([
    [6, -4, 1, 0],
    [-4, 6, -4, 1],
    [1, -4, 6, -4],
    [0, 1, -4, 7],
], dtype=float)


B1 = np.array([
    [1, -2, 3, -1],
    [-2, 6, -2, 3],
    [3, -2, 6, -2],
    [-1, 3, -2, 9],
], dtype=float)


def jacobi(matrix, tol=1e-12, max_steps=1000):
    current = matrix.copy()
    size = len(current)
    vectors = np.eye(size)
    upper = np.triu_indices(size, k=1)

    for step in range(max_steps + 1):
        index = np.argmax(np.abs(current[upper]))
        p, q = upper[0][index], upper[1][index]
        off_diagonal = current[p, q]
        if abs(off_diagonal) <= tol:
            return np.diag(current).copy(), vectors, step

        angle = 0.5 * np.arctan2(
            2 * off_diagonal, current[p, p] - current[q, q]
        )
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.eye(size)
        rotation[np.ix_([p, q], [p, q])] = [
            [cosine, -sine],
            [sine, cosine],
        ]
        current = rotation.T @ current @ rotation
        vectors = vectors @ rotation

    raise RuntimeError("Метод Якоби не достиг заданной точности")


def generalized_eigenpairs(a, b):
    lower = np.linalg.cholesky(a)
    left_product = np.linalg.solve(lower, b)
    symmetric = np.linalg.solve(lower, left_product.T).T
    symmetric = (symmetric + symmetric.T) / 2

    mu, vectors, steps = jacobi(symmetric)
    if np.any(np.abs(mu) <= 1e-12):
        raise ValueError("Обнаружено μ ≈ 0, конечное λ = 1/μ не определено")
    values = 1 / mu
    vectors = np.linalg.solve(lower.T, vectors)
    vectors /= np.linalg.norm(vectors, axis=0)
    order = np.argsort(values)
    return values[order], vectors[:, order], steps


def main():
    np.set_printoptions(precision=10, suppress=True)
    values, vectors, steps = generalized_eigenpairs(A1, B1)
    print(f"Задача 1. Вращений Якоби: {steps}")
    for index, value in enumerate(values):
        vector = vectors[:, index]
        residual = np.linalg.norm(A1 @ vector - value * (B1 @ vector))
        print(f"λ = {value:.10f}, x = {vector}, невязка = {residual:.2e}")


if __name__ == "__main__":
    main()
