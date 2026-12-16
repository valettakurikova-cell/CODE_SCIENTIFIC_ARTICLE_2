import numpy as np
import scipy
from scipy.optimize import broyden1, least_squares, NoConvergence

# Параметры таблицы 1 и единый критерий точности.
SCENARIOS = {
    'Слабосвязанный рынок': dict(A1=100, A2=120, b11=0.8, b22=0.9, b12=0.3, b21=0.25, c1=0.15, c2=0.18),
    'Сильносвязанный рынок': dict(A1=100, A2=120, b11=0.7, b22=0.75, b12=0.5, b21=0.45, c1=0.08, c2=0.09),
}
X0 = np.array([5., 5.])
TOL = 1e-12
MAX_ITER = 5000

class Model:
    def __init__(self, p):
        self.p = p
        self.nf = self.nj = self.nphi = 0

    def demand(self, x):
        p = self.p
        return np.array([p['A1']*np.exp(-p['b11']*x[0]+p['b12']*x[1]),
                         p['A2']*np.exp(-p['b22']*x[1]+p['b21']*x[0])])

    def residual(self, x):
        return self.demand(x) - np.array([self.p['c1'], self.p['c2']])*x**2

    def f(self, x):
        self.nf += 1
        return self.residual(x)

    def jac(self, x):
        self.nj += 1
        p = self.p
        d1, d2 = self.demand(x)
        return np.array([[-p['b11']*d1-2*p['c1']*x[0], p['b12']*d1],
                         [p['b21']*d2, -p['b22']*d2-2*p['c2']*x[1]]])

    def phi(self, x):
        self.nphi += 1
        return np.sqrt(self.demand(x)/np.array([self.p['c1'], self.p['c2']]))


def newton(m):
    x = X0.copy()
    r = m.f(x)
    for k in range(MAX_ITER+1):
        if np.linalg.norm(r) < TOL or k == MAX_ITER:
            return x, k
        x = x - np.linalg.solve(m.jac(x), r)
        r = m.f(x)


def simple_iteration(m, lam=0.1):
    x = X0.copy()
    for k in range(MAX_ITER+1):
        with np.errstate(over='ignore', invalid='ignore'):
            r = m.f(x)
            if not np.all(np.isfinite(r)) or np.linalg.norm(r) < TOL or k == MAX_ITER:
                return x, k
            x = x + lam*(m.phi(x)-x)
        if not np.all(np.isfinite(x)):
            return x, k+1


def broyden(m):
    k = 0
    def callback(x, r):
        nonlocal k
        k += 1
    try:
        x = broyden1(m.f, X0.copy(), f_tol=TOL, f_rtol=np.inf,
                     x_tol=np.inf, x_rtol=np.inf, tol_norm=np.linalg.norm,
                     maxiter=MAX_ITER, callback=callback)
    except NoConvergence as exc:
        x = exc.args[0]
    return x, k


def lm(m):
    # MINPACK не возвращает число итераций LM. nfev не равно числу итераций.
    result = least_squares(m.f, X0.copy(), jac=m.jac, method='lm',
                           ftol=TOL, xtol=TOL, gtol=TOL, max_nfev=MAX_ITER)
    return result.x, None


def run():
    print(f'NumPy {np.__version__}; SciPy {scipy.__version__}; tol={TOL:g}')
    for name, p in SCENARIOS.items():
        print('\n'+name)
        print('Метод | P1 | P2 | ||F||2 | итерации | F | J | Phi | точность достигнута')
        for label, solver in [('Ньютон (контроль)', newton), ('Бройден', broyden),
                              ('Простая итерация (0.1)', simple_iteration), ('Левенберг-Марквардт', lm),
                              ('Простая итерация (1.0)', lambda m: simple_iteration(m, 1.0))]:
            m = Model(p)
            x, k = solver(m)
            # Независимая итоговая проверка не входит в счётчик алгоритма.
            with np.errstate(over='ignore', invalid='ignore'):
                norm = np.linalg.norm(m.residual(x))
            ok = np.all(np.isfinite(x)) and np.all(x > 0) and norm < TOL
            print(f'{label} | {x[0]:.10g} | {x[1]:.10g} | {norm:.3e} | '
                  f'{k if k is not None else "н/д"} | {m.nf} | {m.nj} | {m.nphi} | {"да" if ok else "нет"}')
            if label.startswith('Ньютон'):
                s = np.array([p['c1'], p['c2']])*x**2
                print(f'Контроль: D1=S1={s[0]:.10f}; D2=S2={s[1]:.10f}')

if __name__ == '__main__':
    run()

