from METHODS import rk4_solve, secant_method
import numpy as np
import matplotlib.pyplot as plt
y_right = 1.0
y_left = 0.0
def ode_task4(x, y):
    # y = [y, z], где z = y'
    y_val, z = y
    dydx = z
    dzdx = -3.0 * y_val * z
    return [dydx, dzdx]

def residual_task4(s):
    # s = y'(0)
    _, y_res = rk4_solve(ode_task4, [0, 2.0], [y_left, s], 200)
    return y_res[-1, 0] - y_right

# Ищем начальный наклон методом секущих
s4_opt = secant_method(residual_task4, s0=0.5, s1=2.0)
print(f"Найденный начальный наклон y'(0) = {s4_opt:.6f}")

# Финальное интегрирование
x4, y4_all = rk4_solve(ode_task4, [0, 2.0], [y_left, s4_opt], 200)
y4 = y4_all[:, 0]

print(f" Проверка: y(0) = {y4[0]:.4f}, y(2) = {y4[-1]:.4f}")

plt.figure(figsize=(7, 4))
plt.plot(x4, y4, 'g-', lw=2, label="y(x)")
plt.plot([0, 2], [y_left, y_right], 'ro', label="Граничные точки: (0,0) и (2,1)")
plt.xlabel("x")
plt.ylabel("y(x)")
plt.grid(True)
plt.legend()
plt.show()