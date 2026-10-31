# Квадрат расстояния до кривой xy = 5 (y = 5/x)
def dist_squared(x):
    y = 5.0 / x
    return (x - 5.0)**2 + (y - 8.0)**2

def powell_quadratic_interpolation(f, x1, x2, x3, tol=1e-6, max_iter=50):
    """
    Собственный метод квадратичной аппроксимации Пауэлла (метод парабол).
    По трем точкам строится парабола, вершина которой берется как новое приближение.
    """
    print(f"{'Шаг':<5} | {'x1':<9} | {'x2':<9} | {'x3':<9} | {'Вершина x_m':<12} | {'f(x_m)':<10}")
    print("-" * 65)
    
    for it in range(1, max_iter + 1):
        f1, f2, f3 = f(x1), f(x2), f(x3)
        
        # Формула Пауэлла для вершины параболы
        numerator = (x2**2 - x3**2) * f1 + (x3**2 - x1**2) * f2 + (x1**2 - x2**2) * f3
        denominator = (x2 - x3) * f1 + (x3 - x1) * f2 + (x1 - x2) * f3
        
        if abs(denominator) < 1e-12:
            break
            
        x_m = 0.5 * numerator / denominator
        fm = f(x_m)
        
        print(f"{it:<5d} | {x1:<9.4f} | {x2:<9.4f} | {x3:<9.4f} | {x_m:<12.6f} | {fm:<10.6f}")
        
        # Проверка сходимости
        if abs(x_m - x2) < tol:
            return x_m, fm, it
            
        # Формирование новой тройки точек
        pts = sorted([x1, x2, x3, x_m])
        # Выбираем точку с минимальным значением и её соседей
        vals = [f(p) for p in pts]
        min_idx = int(np.argmin(vals))
        
        if min_idx == 0:
            x1, x2, x3 = pts[0], pts[1], pts[2]
        elif min_idx == 3:
            x1, x2, x3 = pts[1], pts[2], pts[3]
        else:
            x1, x2, x3 = pts[min_idx - 1], pts[min_idx], pts[min_idx + 1]
            
    return x_m, f(x_m), max_iter

# --- Запуск задания 3 ---
print("=" * 65)
print("ЗАДАНИЕ 3: Наименьшее расстояние от (5, 8) до xy = 5 методом Пауэлла")
print("=" * 65)

# Начальные 3 точки в окрестности минимума
x1_init, x2_init, x3_init = 0.5, 0.7, 0.9
x_best, f_best, iters3 = powell_quadratic_interpolation(dist_squared, x1_init, x2_init, x3_init)

y_best = 5.0 / x_best
distance = np.sqrt(f_best)

print("-" * 65)
print(f"Ближайшая точка на кривой: x* = {x_best:.6f}, y* = {y_best:.6f}")
print(f"Проверка условия xy = 5:   {x_best * y_best:.6f}")
print(f"Минимальное расстояние d:  {distance:.6f}")
print("=" * 65)