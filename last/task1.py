import numpy as np

A = np.array([
    [7,-4,3,-2,1,0],
    [-4,8,-4,3,-2,1],
    [3,-4,9,-4,3,-2],
    [-2,3,-4,10,-4,3],
    [1,-2,3,-4,11,-4],
    [0,1,-2,3,-4,12]
], dtype=float)
n = len(A)
r = np.abs(A).sum(axis=1) - np.abs(A.diagonal())
a, b = min(A.diagonal()-r), max(A.diagonal()+r)
def section(title):
    print(f"\n{title}")
    print("-" * 70)


def show_matrix(matrix, width, digits):
    for row in matrix:
        print("  |" + "".join(f"{v:{width}.{digits}f}" for v in row) + "  |")


print("ТРИ НАИМЕНЬШИХ СОБСТВЕННЫХ ЗНАЧЕНИЯ")
print("\nИсходная симметричная матрица A")
show_matrix(A, 4, 0)

section("1. Границы спектра по теореме Гершгорина")
print("   i    a_ii     r_i    a_ii - r_i    a_ii + r_i")
for i, (center, radius) in enumerate(zip(A.diagonal(), r), 1):
    print(f"{i:4}{center:8g}{radius:8g}{center-radius:14g}{center+radius:14g}")
print(f"\nВсе {n} собственных значений лежат на отрезке [{a:g}; {b:g}].")

# Приведение к трёхдиагональному виду отражениями Хаусхолдера
T = A.copy()
for j in range(n-2):
    u = T[j+1:, j].copy()
    norm = np.linalg.norm(u)
    if norm == 0:
        continue
    u[0] += np.copysign(norm, u[0])
    H = np.eye(n)
    H[j+1:, j+1:] -= 2*np.outer(u,u)/(u@u)
    T = H @ T @ H.T

d, c = np.diag(T), np.diag(T, 1)
section("2. Приведение к трёхдиагональному виду методом Хаусхолдера")
print("Матрица T после четырёх отражений (округление до 5 знаков)")
show_matrix(np.triu(np.tril(T, 1), -1), 10, 5)
def sturm(x):
    p = [1., d[0]-x]
    for i in range(1,n):
        p.append((d[i]-x)*p[-1] - c[i-1]**2*p[-2])
    signs = '+'
    for v in p[1:]:
        if v == 0:
            signs += '-' if signs[-1]=='+' else '+'
        else:
            signs += '+' if v>0 else '-'
    return sum(s!=t for s,t in zip(signs,signs[1:])), signs

section("3. Локализация собственных значений по Штурму")
print("N(x) равно числу собственных значений, не превышающих x.")
print("При нуле берём знак, противоположный предыдущему.\n")
print("    x  |  P0  P1  P2  P3  P4  P5  P6  |  N(x)")
points = [a] + [x for x in range(3, 8) if a < x < b] + [b]
intervals = {}
for i, x in enumerate(points):
    count, signs = sturm(x)
    print(f"{x:5g}  |   {'   '.join(signs)}  |  {count:3}")
    if i and count == previous + 1:
        intervals[count] = (points[i-1], x)
    previous = count

section("4. Уточнение границ делением в золотой пропорции")
eps = 1e-12
tau = (np.sqrt(5)-1)/2
print(f"Доля отрезка = {tau:.6f}. Конечная ширина отрезка < {eps:g}.")
print("Если N(x) < k, сдвигаем левую границу, иначе правую.\n")
print("  k   Интервал   Шагов     Левая граница      Правая граница")


def locate(k, lo, hi):
    initial = f"({lo:g}; {hi:g}]"
    steps = 0
    while hi-lo >= eps:
        x = lo + tau*(hi-lo)
        if sturm(x)[0] < k:
            lo = x
        else:
            hi = x
        steps += 1
    print(f"{k:3}   {initial:10}{steps:5}   {lo:17.14f}   {hi:17.14f}")
    return (lo+hi)/2


roots = [locate(k, *intervals.get(k, (a, b))) for k in (1, 2, 3)]
reference = np.linalg.eigvalsh(A)[:3]
error = np.max(np.abs(roots-reference))
section("Ответ. Три наименьших собственных значения")
for k, value in enumerate(roots, 1):
    print(f"  {k})  {value:.12f}")
print(f"\nМаксимальное расхождение с NumPy: {error:.2e}")
np.testing.assert_allclose(roots, reference, atol=eps, rtol=0)

