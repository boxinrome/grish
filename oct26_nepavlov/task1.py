import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# 1. ОПРЕДЕЛЕНИЕ ФУНКЦИИ И ЕЕ ГРАДИЕНТА
# =====================================================================
def f(x):
    x1, x2 = x[0], x[1]
    return 10.0 * x1**2 + 3.0 * x2**2 - 10.0 * x1 * x2 + 2.0 * x1

def grad_f(x):
    x1, x2 = x[0], x[1]
    df_dx1 = 20.0 * x1 - 10.0 * x2 + 2.0
    df_dx2 = -10.0 * x1 + 6.0 * x2
    return np.array([df_dx1, df_dx2], dtype=float)

# =====================================================================
# 2. ОДНОМЕРНЫЙ ПОИСК ШАГА (МЕТОД ЗОЛОТОГО СЕЧЕНИЯ)
# =====================================================================
def line_search_golden(func, x_curr, direction, bracket=(0.0, 3.0), tol=1e-8):
    """
    Ищет оптимальный шаг alpha > 0, минимизируя phi(alpha) = func(x + alpha * direction).
    """
    phi_ratio = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = bracket
    
    alpha1 = b - phi_ratio * (b - a)
    alpha2 = a + phi_ratio * (b - a)
    
    val1 = func(x_curr + alpha1 * direction)
    val2 = func(x_curr + alpha2 * direction)
    
    while abs(b - a) > tol:
        if val1 < val2:
            b = alpha2
            alpha2 = alpha1
            val2 = val1
            alpha1 = b - phi_ratio * (b - a)
            val1 = func(x_curr + alpha1 * direction)
        else:
            a = alpha1
            alpha1 = alpha2
            val1 = val2
            alpha2 = a + phi_ratio * (b - a)
            val2 = func(x_curr + alpha2 * direction)
            
    return 0.5 * (a + b)

# =====================================================================
# 3. СОБСТВЕННЫЙ МЕТОД ФЛЕТЧЕРА-РИВСА
# =====================================================================
def fletcher_reeves(x0, tol=1e-7, max_iter=20):
    x = np.array(x0, dtype=float)
    g = grad_f(x)
    d = -g  # Начальное направление — наискорейший спуск
    
    trajectory = [np.copy(x)]
    
    print(f"{'Итерация':<9} | {'x1':<10} | {'x2':<10} | {'f(x)':<12} | {'||grad||':<12}")
    print("-" * 62)
    print(f"{0:<9d} | {x[0]:<10.6f} | {x[1]:<10.6f} | {f(x):<12.6f} | {np.linalg.norm(g):<12.6e}")
    
    for it in range(1, max_iter + 1):
        if np.linalg.norm(g) < tol:
            break
            
        # 1. Поиск оптимального шага альфа вдоль направления d
        alpha = line_search_golden(f, x, d)
        
        # 2. Обновление точки
        x_next = x + alpha * d
        trajectory.append(np.copy(x_next))
        
        # 3. Вычисление нового градиента
        g_next = grad_f(x_next)
        
        # 4. Коэффициент Флетчера-Ривса beta = ||g_{k+1}||^2 / ||g_k||^2
        beta = np.dot(g_next, g_next) / np.dot(g, g)
        
        # 5. Новое сопряженное направление
        d = -g_next + beta * d
        
        x = x_next
        g = g_next
        
        print(f"{it:<9d} | {x[0]:<10.6f} | {x[1]:<10.6f} | {f(x):<12.6f} | {np.linalg.norm(g):<12.6e}")
        
    return x, f(x), np.array(trajectory)

# =====================================================================
# 4. ЗАПУСК И СРАВНЕНИЕ
# =====================================================================
x_start = np.array([0.0, 0.0])
x_min, f_min, traj = fletcher_reeves(x_start)

# Аналитические значения
x_true = np.array([-0.6, -1.0])
f_true = f(x_true)

print("=" * 62)
print("РЕЗУЛЬТАТЫ:")
print(f"  Численный минимум:    x1 = {x_min[0]:.7f}, x2 = {x_min[1]:.7f}")
print(f"  Значение функции:     f(x*) = {f_min:.7f}")
print(f"  Аналитический корень: x1 = {x_true[0]:.7f}, x2 = {x_true[1]:.7f}, f = {f_true:.7f}")
print(f"  Погрешность:          {np.linalg.norm(x_min - x_true):.2e}")
print("=" * 62)

# =====================================================================
# 5. ВИЗУАЛИЗАЦИЯ ТРАЕКТОРИИ СПУСКА
# =====================================================================
x1_grid = np.linspace(-1.2, 0.4, 400)
x2_grid = np.linspace(-1.6, 0.4, 400)
X1, X2 = np.meshgrid(x1_grid, x2_grid)
Z = 10.0 * X1**2 + 3.0 * X2**2 - 10.0 * X1 * X2 + 2.0 * X1

plt.figure(figsize=(8, 6), dpi=100)
contours = plt.contour(X1, X2, Z, levels=30, cmap='viridis')
plt.clabel(contours, inline=True, fontsize=8)

# Траектория
plt.plot(traj[:, 0], traj[:, 1], 'r-o', lw=2, markersize=6, label='Итерации метода Флетчера-Ривса')
plt.plot(0.0, 0.0, 'bs', markersize=8, label='Старт (0, 0)')
plt.plot(x_true[0], x_true[1], 'g*', markersize=12, label='Точный минимум (-0.6, -1.0)')

plt.title("Минимизация методом Флетчера-Ривса", fontsize=12)
plt.xlabel("$x_1$", fontsize=11)
plt.ylabel("$x_2$", fontsize=11)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()