import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# 1. ПАРАМЕТРЫ ЗАДАЧИ
# =====================================================================
L = 10.0            # Длина ямы
N = 500             # Число узлов пространственной сетки
x = np.linspace(0.0, L, N)
dx = x[1] - x[0]

dt = 0.001          # Шаг по времени
T_final = 0.6       # Полное время моделирования
steps = int(T_final / dt)

# Потенциальный барьер
V0 = 25.0           # Высота барьера
x_b_left = 4.7      # Начало барьера
x_b_right = 5.3     # Конец барьера

V = np.zeros(N)
V[(x >= x_b_left) & (x <= x_b_right)] = V0

# Параметры волнового пакета
x0 = 2.5            # Центр пакета
sigma = 0.4         # Ширина пакета
k0 = 5.0            # Волновое число (E = k0^2 / 2 = 12.5 < V0 = 25.0)

print(f"Энергия пакета E = {k0**2 / 2:.2f}, Высота барьера V0 = {V0:.2f} (E < V0)")

# =====================================================================
# 2. НАЧАЛЬНОЕ СОСТОЯНИЕ И ЕГО НОРМИРОВКА
# =====================================================================
psi = np.exp(-((x - x0) ** 2) / (2.0 * sigma ** 2)) * np.exp(1j * k0 * x)
psi[0] = 0.0
psi[-1] = 0.0

# Нормировка integral(|psi|^2 dx) = 1
norm = np.sqrt(np.sum(np.abs(psi)**2) * dx)
psi = psi / norm

# =====================================================================
# 3. МАТРИЦЫ СХЕМЫ КРАНКА — НИКОЛСОН
#    A * psi^{n+1} = B * psi^n
# =====================================================================
# Диагонали трехдиагональной матрицы A:
# d_j = 1 + i*(dt/2)*(1/dx^2 + V_j)
# u_j = l_j = -i*dt / (4*dx^2)

r = 1j * dt / (4.0 * dx**2)

diag_A = 1.0 + 2.0 * r + 1j * (dt / 2.0) * V
upper_A = -r * np.ones(N)
lower_A = -r * np.ones(N)

diag_B = 1.0 - 2.0 * r - 1j * (dt / 2.0) * V
upper_B = r * np.ones(N)
lower_B = r * np.ones(N)

def solve_complex_tridiagonal(lower, diag, upper, rhs):
    """
    Собственный алгоритм прогонки (Томаса) для комплексных чисел.
    """
    n = len(rhs)
    c_prime = np.zeros(n, dtype=complex)
    d_prime = np.zeros(n, dtype=complex)
    sol = np.zeros(n, dtype=complex)
    
    # Прямой ход
    c_prime[0] = upper[0] / diag[0]
    d_prime[0] = rhs[0] / diag[0]
    for i in range(1, n):
        denom = diag[i] - lower[i] * c_prime[i - 1]
        c_prime[i] = upper[i] / denom
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom
        
    # Обратный ход
    sol[-1] = d_prime[-1]
    for i in range(n - 2, -1, -1):
        sol[i] = d_prime[i] - c_prime[i] * sol[i + 1]
        
    return sol

# =====================================================================
# 4. ЭВОЛЮЦИЯ ВО ВРЕМЕНИ
# =====================================================================
snapshots = {}
record_times = [0.0, 0.2, 0.4, 0.6]

current_time = 0.0
snapshots[0.0] = np.abs(psi)**2

for step in range(1, steps + 1):
    current_time += dt
    
    # Правая часть: r_vec = B * psi
    rhs = diag_B * psi
    rhs[1:] += lower_B[1:] * psi[:-1]
    rhs[:-1] += upper_B[:-1] * psi[1:]
    
    # Граничные условия Дирихле: psi(0) = psi(L) = 0
    rhs[0] = 0.0
    rhs[-1] = 0.0
    
    # Решаем СЛАУ
    psi = solve_complex_tridiagonal(lower_A, diag_A, upper_A, rhs)
    psi[0] = 0.0
    psi[-1] = 0.0
    
    # Сохраняем срезы для графика
    for t_rec in record_times[1:]:
        if abs(current_time - t_rec) < dt / 2:
            snapshots[t_rec] = np.abs(psi)**2

# =====================================================================
# 5. ВИЗУАЛИЗАЦИЯ
# =====================================================================
plt.figure(figsize=(10, 5), dpi=100)

colors = ['blue', 'orange', 'purple', 'green']
for (t_val, prob), col in zip(snapshots.items(), colors):
    plt.plot(x, prob, color=col, lw=2, label=f'$t = {t_val:.1f}$')

# Отрисовка барьера (масштабированного для наглядности)
plt.fill_between(x, 0, V / V0 * np.max(snapshots[0.0]), color='gray', alpha=0.35, label=f'Барьер $V_0={V0}$')

plt.title("Задача 2: Туннелирование волнового пакета сквозь барьер ($E < V_0$)", fontsize=12)
plt.xlabel("Координата x")
plt.ylabel(r"Плотность вероятности $|\psi(x, t)|^2$")
plt.xlim(0, L)
plt.ylim(0, np.max(snapshots[0.0]) * 1.15)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()