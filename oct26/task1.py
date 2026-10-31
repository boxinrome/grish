import numpy as np

# Целевая функция
def f1(x):
    return 16.0 * x**3 + 3.0 * x**2 - 2.0 * x

def golden_section_search(f, a, b, tol=1e-7, max_iter=100):
    """
    Собственный метод золотого сечения для поиска минимума f(x) на [a, b].
    """
    phi = (np.sqrt(5.0) - 1.0) / 2.0  # ~ 0.6180339887
    
    x1 = b - phi * (b - a)
    x2 = a + phi * (b - a)
    f1_val = f(x1)
    f2_val = f(x2)
    
    print(f"{'Итерация':<10} | {'a':<10} | {'b':<10} | {'x_min':<10} | {'f(x_min)':<12}")
    print("-" * 62)
    
    for it in range(1, max_iter + 1):
        x_mid = 0.5 * (a + b)
        if it <= 5 or abs(b - a) < tol:
            print(f"{it:<10d} | {a:<10.6f} | {b:<10.6f} | {x_mid:<10.6f} | {f(x_mid):<12.6f}")
            if it == 5 and abs(b - a) >= tol:
                print("... (промежуточные итерации) ...")
        
        if abs(b - a) < tol:
            return x_mid, f(x_mid), it
            
        if f1_val < f2_val:
            b = x2
            x2 = x1
            f2_val = f1_val
            x1 = b - phi * (b - a)
            f1_val = f(x1)
        else:
            a = x1
            x1 = x2
            f1_val = f2_val
            x2 = a + phi * (b - a)
            f2_val = f(x2)
            
    x_opt = 0.5 * (a + b)
    return x_opt, f(x_opt), max_iter

# --- Запуск задания 1 ---
print("=" * 62)
print("ЗАДАНИЕ 1: Минимизация f(x) = 16x^3 + 3x^2 - 2x при x >= 0")
print("=" * 62)

# Так как x >= 0, берем отрезок [0, 1]
x_num, f_num, iters = golden_section_search(f1, a=0.0, b=1.0, tol=1e-6)

# Аналитическое решение: 48x^2 + 6x - 2 = 0 => x = (-3 + sqrt(105)) / 48
x_exact = (-3.0 + np.sqrt(105.0)) / 48.0
f_exact = f1(x_exact)

print("-" * 62)
print(f"Численное решение (метод золотого сечения):")
print(f"  x* = {x_num:.7f},  f(x*) = {f_num:.7f}  (за {iters} итераций)")
print(f"Аналитическое решение:")
print(f"  x_точн = {x_exact:.7f},  f(x_точн) = {f_exact:.7f}")
print(f"Абсолютная погрешность: |x* - x_точн| = {abs(x_num - x_exact):.2e}")
print("=" * 62 + "\n")