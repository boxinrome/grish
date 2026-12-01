import numpy as np
import matplotlib.pyplot as plt

alpha = 0.05
sigma = 2.7e-9
T0 = 200.0

L = 10.0            
T_left = 300.0      
T_right = 400.0     
N_steps = 1000     


def derivatives(x, state):
    T, z = state
    T_clamped = max(T, 0.0)
    
    dT_dx = z
    dz_dx = alpha * (T_clamped - T0) + sigma * (T_clamped**4 - T0**4)
    dz_dx = alpha * (T_clamped - T0) + sigma * (T_clamped**4 - T0**4)
    return np.array([dT_dx, dz_dx])
    # return np.array([z, alpha * (T - T0)])

def solve_rk4(s_guess):
    """
    Интегрирует систему от x=0 до x=L при T(0)=T_left и наклоне z(0)=s_guess
    """
    h = L / N_steps
    x = np.linspace(0.0, L, N_steps + 1)
    
    T = np.zeros(N_steps + 1)
    z = np.zeros(N_steps + 1)
    
    T[0] = T_left
    z[0] = s_guess
    
    for i in range(N_steps):
        xi = x[i]
        yi = np.array([T[i], z[i]])
        
        k1 = derivatives(xi, yi)
        k2 = derivatives(xi + 0.5 * h, yi + 0.5 * h * k1)
        k3 = derivatives(xi + 0.5 * h, yi + 0.5 * h * k2)
        k4 = derivatives(xi + h, yi + h * k3)
        
        y_next = yi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        
        T[i + 1] = y_next[0]
        z[i + 1] = y_next[1]
        
        # Если решение начинает улетать в бесконечность, прерываем
        if np.isnan(T[i + 1]) or T[i + 1] > 2000.0:
            T[i + 1:] = 2000.0
            break

    return x, T


def shooting_method(s_low, s_high, tol=1e-5, max_iter=60):
    """
    Ищет начальный наклон s = T'(0), при котором T(10) = T_right
    """
    _, T_eval_low = solve_rk4(s_low)
    err_low = T_eval_low[-1] - T_right
    
    _, T_eval_high = solve_rk4(s_high)
    err_high = T_eval_high[-1] - T_right
    
    if err_low * err_high > 0:
        raise ValueError(f"На концах отрезка [{s_low}, {s_high}] одинаковый знак невязки!")
    
    for iteration in range(1, max_iter + 1):
        s_mid = 0.5 * (s_low + s_high)
        _, T_eval_mid = solve_rk4(s_mid)
        err_mid = T_eval_mid[-1] - T_right
        
        print(f"Итерация {iteration:2d}: наклон s = {s_mid:9.4f}, невязка T(10) - 400 = {err_mid:9.4f}")
        
        if abs(err_mid) < tol or (s_high - s_low) < tol:
            return s_mid
        
        if err_low * err_mid < 0:
            s_high = s_mid
            err_high = err_mid
        else:
            s_low = s_mid
            err_low = err_mid
            
    return 0.5 * (s_low + s_high)


print("--- Запуск метода пристрелки ---")
s_optimal = shooting_method(s_low=-60.0, s_high=0.0)
print(f"\n Найден начальный наклон T'(0) = {s_optimal:.4f} K/м\n")

x_res, T_res = solve_rk4(s_optimal)

print(f"Проверка граничных условий:")
print(f"  T(0)  = {T_res[0]:.2f} K  (должно быть {T_left} K)")
print(f"  T(10) = {T_res[-1]:.2f} K  (должно быть {T_right} K)")


plt.figure(figsize=(8, 4.5), dpi=100)
plt.plot(x_res, T_res, 'b-', lw=2.5, label='Численное распределение T(x)')
plt.axhline(T0, color='gray', linestyle='--', label=f'Среда T₀ = {T0} K')
plt.plot([0, 10], [T_left, T_right], 'ro', markersize=7, label='Граничные точки (300 K, 400 K)')

plt.xlabel("Координата вдоль стержня x, м", fontsize=11)
plt.ylabel("Температура T, К", fontsize=11)
plt.xlim(0, 10)
plt.ylim(180, 420)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(loc='lower right', frameon=True)
plt.tight_layout()
plt.show()