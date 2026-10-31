import numpy as np
import matplotlib.pyplot as plt
from METHODS import simpson, gauss_solve

# =====================================================================
# 2. БАЗИСНЫЕ ФУНКЦИИ И ИХ ПРОИЗВОДНЫЕ
#    phi_i(x) = x^i * (1 - x) = x^i - x^(i+1)
# =====================================================================

def phi(i, x):
    return (x ** i) * (1.0 - x)

def dphi(i, x):
    # phi'_i(x) = i * x^(i-1) - (i+1) * x^i
    return i * (x ** (i - 1)) - (i + 1.0) * (x ** i)


# =====================================================================
# 3. РЕШЕНИЕ ЗАДАЧИ 1
# =====================================================================
n_basis = 3  # Количество базисных функций

# Формирование СЛАУ для задачи 1:
# A_ji = integral(phi_i' * phi_j' + phi_i * phi_j)
# b_j  = integral(x * phi_j)
A1 = np.zeros((n_basis, n_basis))
b1 = np.zeros(n_basis)

for j in range(n_basis):
    for i in range(n_basis):
        integrand_A = lambda x, i=i+1, j=j+1: dphi(i, x) * dphi(j, x) + phi(i, x) * phi(j, x)
        A1[j, i] = simpson(integrand_A, 0.0, 1.0)
        
    integrand_b = lambda x, j=j+1: x * phi(j, x)
    b1[j] = simpson(integrand_b, 0.0, 1.0)

# Решение СЛАУ собственным методом Гаусса
c1 = gauss_solve(A1, b1)

print("=" * 55)
print("ЗАДАЧА 1: -y'' + y = x")
print("Коэффициенты c_i метода Галеркина:")
for idx, ci in enumerate(c1, start=1):
    print(f"  c_{idx} = {ci:+.6f}")

# Функция приближенного решения
def y1_approx(x):
    return sum(c1[i] * phi(i + 1, x) for i in range(n_basis))

# Точное решение задачи 1
def y1_exact(x):
    return x - np.sinh(x) / np.sinh(1.0)


# =====================================================================
# 4. РЕШЕНИЕ ЗАДАЧИ 2
# =====================================================================
A2 = np.zeros((n_basis, n_basis))
b2 = np.zeros(n_basis)

# Формирование СЛАУ для задачи 2:
# A_ji = integral((1 + x) * phi_i' * phi_j')
# b_j  = integral(1 * phi_j)
for j in range(n_basis):
    for i in range(n_basis):
        integrand_A = lambda x, i=i+1, j=j+1: (1.0 + x) * dphi(i, x) * dphi(j, x)
        A2[j, i] = simpson(integrand_A, 0.0, 1.0)
        
    integrand_b = lambda x, j=j+1: 1.0 * phi(j, x)
    b2[j] = simpson(integrand_b, 0.0, 1.0)

c2 = gauss_solve(A2, b2)

print("\n" + "=" * 55)
print("ЗАДАЧА 2: -((1+x)y')' = 1")
print("Коэффициенты c_i метода Галеркина:")
for idx, ci in enumerate(c2, start=1):
    print(f"  c_{idx} = {ci:+.6f}")

# Функция приближенного решения
def y2_approx(x):
    return sum(c2[i] * phi(i + 1, x) for i in range(n_basis))

# Точное решение задачи 2
def y2_exact(x):
    return np.log(1.0 + x) / np.log(2.0) - x


# =====================================================================
# 5. СРАВНЕНИЕ И ПОГРЕШНОСТЬ
# =====================================================================
x_grid = np.linspace(0.0, 1.0, 200)

err1 = np.max(np.abs(y1_approx(x_grid) - y1_exact(x_grid)))
err2 = np.max(np.abs(y2_approx(x_grid) - y2_exact(x_grid)))

print("\n" + "=" * 55)
print(f"Максимальная погрешность для задачи 1: {err1:.2e}")
print(f"Максимальная погрешность для задачи 2: {err2:.2e}")
print("=" * 55)


# =====================================================================
# 6. ПОСТРОЕНИЕ ГРАФИКОВ
# =====================================================================
plt.figure(figsize=(12, 5))

# График к Задаче 1
plt.subplot(1, 2, 1)
plt.plot(x_grid, y1_exact(x_grid), 'k-', lw=3, label='Точное решение')
plt.plot(x_grid, y1_approx(x_grid), 'r--', lw=2, label=f'Галеркин (n={n_basis})')
plt.title("Задача 1: $-y'' + y = x$", fontsize=12)
plt.xlabel("x")
plt.ylabel("y(x)")
plt.grid(True, linestyle=':')
plt.legend()

# График к Задаче 2
plt.subplot(1, 2, 2)
plt.plot(x_grid, y2_exact(x_grid), 'k-', lw=3, label='Точное решение')
plt.plot(x_grid, y2_approx(x_grid), 'b--', lw=2, label=f'Галеркин (n={n_basis})')
plt.title(r"Задача 2: $-\frac{d}{dx}\left((1+x)\frac{dy}{dx}\right) = 1$", fontsize=12)
plt.xlabel("x")
plt.ylabel("y(x)")
plt.grid(True, linestyle=':')
plt.legend()

plt.tight_layout()
plt.show()