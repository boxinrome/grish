from METHODS import rk4_solve, secant_method
import numpy as np
import matplotlib.pyplot as plt

def thomas_algorithm(A, B, C, D):
    """
    Метод прогонки для трехдиагональной СЛАУ:
    A_i * y_{i-1} + B_i * y_i + C_i * y_{i+1} = D_i,  i = 0 ... n-1
    A[0] = 0, C[n-1] = 0
    """
    n = len(D)
    alpha = np.zeros(n)
    beta = np.zeros(n)
    y = np.zeros(n)

    # Прямой ход
    alpha[0] = -C[0] / B[0]
    beta[0] = D[0] / B[0]
    for i in range(1, n):
        denom = B[i] + A[i] * alpha[i - 1]
        if i < n - 1:
            alpha[i] = -C[i] / denom
        beta[i] = (D[i] - A[i] * beta[i - 1]) / denom

    # Обратный ход
    y[-1] = beta[-1]
    for i in range(n - 2, -1, -1):
        y[i] = alpha[i] * y[i + 1] + beta[i]

    return y

# Параметры сетки
N = 100
L3 = np.pi / 2
h = L3 / N
x3 = np.linspace(0, L3, N + 1)

# Коэффициенты трехдиагональной системы (размерность N+1)
A = np.zeros(N + 1)
B = np.zeros(N + 1)
C = np.zeros(N + 1)
D = np.zeros(N + 1)

# Левый узел i = 0: y_0 = 0
B[0] = 1.0
C[0] = 0.0
D[0] = 0

# Внутренние узлы i = 1 ... N-1
for i in range(1, N):
    A[i] = 1.0
    B[i] = 4.0 * h**2 - 2.0
    C[i] = 1.0
    D[i] = -4.0 * (h**2) * x3[i]

# Правый узел i = N: 2*y_{N-1} + (4h^2 - 2)*y_N = -4h^2*x_N
A[N] = 2.0
B[N] = 4.0 * h**2 - 2.0
C[N] = 0.0
D[N] = -4.0 * (h**2) * x3[N] -6*h

# Решение методом прогонки
y3 = thomas_algorithm(A, B, C, D)

# Точное решение 
y3_exact = -0.5 * np.sin(2.0 * x3) - x3
print(f"погрешность разностной схемы: {np.max(np.abs(y3 - y3_exact)):.2e}")

plt.figure(figsize=(7, 4))
plt.plot(x3, y3, 'ro', markersize=3, label="метод конечных разностей ")
plt.plot(x3, y3_exact, 'b-', lw=1.5, label="точное решение: -0.5*sin(2x) - x")
plt.xlabel("x")
plt.ylabel("y(x)")
plt.grid(True)
plt.legend()
plt.show()