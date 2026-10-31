import numpy as np
import matplotlib.pyplot as plt


def rk4_step(f, x, y, h):
    """Один шаг классического метода Рунге — Кутты 4-го порядка"""
    k1 = np.array(f(x, y))
    k2 = np.array(f(x + 0.5 * h, y + 0.5 * h * k1))
    k3 = np.array(f(x + 0.5 * h, y + 0.5 * h * k2))
    k4 = np.array(f(x + h, y + h * k3))
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

def rk4_solve(f, x_span, y0, num_steps):
    """Интегрирование системы ОДУ методом RK4 на равномерной сетке"""
    x0, x_end = x_span
    x = np.linspace(x0, x_end, num_steps + 1)
    h = (x_end - x0) / num_steps
    
    y = np.zeros((num_steps + 1, len(y0)))
    y[0] = y0
    
    for i in range(num_steps):
        y[i + 1] = rk4_step(f, x[i], y[i], h)
        
    return x, y

def secant_method(phi, s0, s1, tol=1e-7, max_iter=50):
    """Метод секущих для нахождения корня функции невязки phi(s) = 0"""
    f0 = phi(s0)
    for _ in range(max_iter):
        f1 = phi(s1)
        if abs(f1) < tol or abs(s1 - s0) < tol:
            return s1
        # Формула секущих
        s_next = s1 - f1 * (s1 - s0) / (f1 - f0)
        s0, s1 = s1, s_next
        f0 = f1
    return s1

def simpson(func, a, b, n_steps=400):
    """
    Собственный метод Симпсона для вычисления определенного интеграла.
    n_steps должно быть четным числом.
    """
    if n_steps % 2 != 0:
        n_steps += 1
    h = (b - a) / n_steps
    x = np.linspace(a, b, n_steps + 1)
    y = np.array([func(xi) for xi in x])
    
    integral = y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2])
    return (h / 3.0) * integral


def gauss_solve(A, b):
    """
    Собственный метод Гаусса с частичным выбором главного элемента
    для решения СЛАУ: A * c = b.
    """
    n = len(b)
    # Создаем расширенную матрицу
    M = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
    
    # Прямой ход
    for i in range(n):
        # Поиск максимального по модулю элемента в столбце i
        pivot_row = i + np.argmax(np.abs(M[i:, i]))
        if abs(M[pivot_row, i]) < 1e-12:
            raise ValueError("Матрица вырождена или близка к вырожденной!")
        
        # Перестановка строк
        if pivot_row != i:
            M[[i, pivot_row]] = M[[pivot_row, i]]
            
        # Зануление элементов под диагональю
        for k in range(i + 1, n):
            factor = M[k, i] / M[i, i]
            M[k, i:] -= factor * M[i, i:]
            
    # Обратный ход
    c = np.zeros(n)
    for i in range(n - 1, -1, -1):
        c[i] = (M[i, -1] - np.dot(M[i, i + 1:n], c[i + 1:n])) / M[i, i]
        
    return c