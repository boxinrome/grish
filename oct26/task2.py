# Целевая функция Розенброка
def rosenbrock(point):
    x, y = point[0], point[1]
    return 100.0 * (y - x**2)**2 + (1.0 - x)**2

def line_search_golden(f, p, d, bracket=(-5.0, 5.0), tol=1e-6):
    """
    Одномерная минимизация функции f(p + lambda * d) по lambda методом золотого сечения.
    """
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = bracket
    
    x1 = b - phi * (b - a)
    x2 = a + phi * (b - a)
    
    f1 = f(p + x1 * d)
    f2 = f(p + x2 * d)
    
    while abs(b - a) > tol:
        if f1 < f2:
            b = x2
            x2 = x1
            f2 = f1
            x1 = b - phi * (b - a)
            f1 = f(p + x1 * d)
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = a + phi * (b - a)
            f2 = f(p + x2 * d)
            
    lam_opt = 0.5 * (a + b)
    return lam_opt

def powell_2d(f, x0, tol=1e-6, max_iter=50):
    """
    Собственный метод сопряженных направлений Пауэлла для двумерной оптимизации.
    """
    p = np.array(x0, dtype=float)
    directions = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    
    print(f"{'Итерация':<10} | {'Точка (x, y)':<25} | {'f(x, y)':<15}")
    print("-" * 55)
    print(f"{0:<10d} | ({p[0]:8.4f}, {p[1]:8.4f})         | {f(p):<15.6f}")
    
    for it in range(1, max_iter + 1):
        p_start = np.copy(p)
        
        # Последовательный спуск вдоль направлений
        for d in directions:
            lam = line_search_golden(f, p, d)
            p = p + lam * d
            
        # Новое сопряженное направление
        d_new = p - p_start
        norm_d = np.linalg.norm(d_new)
        
        if norm_d < tol or abs(f(p_start) - f(p)) < tol:
            print(f"{it:<10d} | ({p[0]:8.4f}, {p[1]:8.4f})         | {f(p):<15.6f}")
            return p, f(p), it
            
        # Спуск вдоль нового направления
        d_new = d_new / norm_d
        lam = line_search_golden(f, p, d_new)
        p = p + lam * d_new
        
        # Обновление направлений: заменяем первое на новое
        directions[0] = directions[1]
        directions[1] = d_new
        
        print(f"{it:<10d} | ({p[0]:8.4f}, {p[1]:8.4f})         | {f(p):<15.6f}")
        
    return p, f(p), max_iter

# --- Запуск задания 2 ---
print("=" * 55)
print("ЗАДАНИЕ 2: Метод Пауэлла для функции Розенброка")
print("Начальная точка: x0 = (-1, 1)")
print("=" * 55)

x0 = np.array([-1.0, 1.0])
x_opt, f_min, iters2 = powell_2d(rosenbrock, x0)

print("-" * 55)
print(f"Найденный минимум: x = {x_opt[0]:.6f}, y = {x_opt[1]:.6f}")
print(f"Значение функции f(x*, y*) = {f_min:.6e}")
print(f"Точный теоретический минимум: (1.000000, 1.000000), f = 0")
print("=" * 55 + "\n")