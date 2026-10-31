import numpy as np
import matplotlib.pyplot as plt
from METHODS import simpson, gauss_solve
# =====================================================================
# 1. СОБСТВЕННЫЕ ЧИСЛЕННЫЕ МЕТОДЫ (Интегрирование + СЛАУ)
# =====================================================================

def simpson(f, a, b, n_steps=600):
    """Собственный метод Симпсона для определенного интеграла."""
    if n_steps % 2 != 0:
        n_steps += 1
    h = (b - a) / n_steps
    x = np.linspace(a, b, n_steps + 1)
    y = np.array([f(xi) for xi in x])
    return (h / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2]))

def gauss_solve(A, b):
    """Собственный метод Гаусса с выбором главного элемента."""
    n = len(b)
    M = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
    
    # Прямой ход
    for i in range(n):
        pivot = i + np.argmax(np.abs(M[i:, i]))
        if abs(M[pivot, i]) < 1e-14:
            raise ValueError("Матрица вырождена!")
        if pivot != i:
            M[[i, pivot]] = M[[pivot, i]]
        for k in range(i + 1, n):
            factor = M[k, i] / M[i, i]
            M[k, i:] -= factor * M[i, i:]
            
    # Обратный ход
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, -1] - np.dot(M[i, i + 1:n], x[i + 1:n])) / M[i, i]
    return x

# =====================================================================
# 2. БАЗИСНЫЕ ФУНКЦИИ
# =====================================================================

def phi(i, x):
    # phi_i(x) = x^i * (1 - x)
    return (x ** i) * (1.0 - x)

def dphi(i, x):
    # phi'_i(x) = i * x^(i-1) - (i+1) * x^i
    return i * (x ** (i - 1)) - (i + 1.0) * (x ** i)

# =====================================================================
# 3. ПОСТРОЕНИЕ И РЕШЕНИЕ СИСТЕМЫ ГАЛЕРКИНА
# =====================================================================

n = 6  # Число базисных функций (для учета погранслоя берем n=6)

A = np.zeros((n, n))
b = np.zeros(n)

for j in range(n):
    j_idx = j + 1
    for i in range(n):
        i_idx = i + 1
        # Слабая форма: int(phi_i' * phi_j' + 10 * phi_i' * phi_j)
        integrand_A = lambda x, i=i_idx, j=j_idx: dphi(i, x) * dphi(j, x) + 10.0 * dphi(i, x) * phi(j, x)
        A[j, i] = simpson(integrand_A, 0.0, 1.0)
        
    integrand_b = lambda x, j=j_idx: -10.0 * phi(j, x)
    b[j] = simpson(integrand_b, 0.0, 1.0)

# Находим неизвестные коэффициенты c_i
c = gauss_solve(A, b)

print("--- Результаты решения задачи 1 методом Галеркина ---")
for idx, ci in enumerate(c, start=1):
    print(f"c_{idx} = {ci:+.6e}")

# Приближенное и точное решения
def y_galerkin(x):
    val = x.copy()  # y0(x) = x
    for i in range(n):
        val += c[i] * phi(i + 1, x)
    return val

def y_exact(x):
    return (np.exp(10.0 * x) - 1.0) / (np.exp(10.0) - 1.0)

# =====================================================================
# 4. ГРАФИК
# =====================================================================

x_grid = np.linspace(0.0, 1.0, 400)
y_num = y_galerkin(x_grid)
y_true = y_exact(x_grid)

plt.figure(figsize=(8, 4.8), dpi=100)
plt.plot(x_grid, y_true, 'k-', lw=3, label='Точное решение: $(e^{10x}-1)/(e^{10}-1)$')
plt.plot(x_grid, y_num, 'r--', lw=2, label=f'Метод Галеркина ($n={n}$)')
plt.title("Задача 1: $-y'' + 10y' = 0, \\quad y(0)=0, y(1)=1$", fontsize=12)
plt.xlabel("x")
plt.ylabel("y(x)")
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()