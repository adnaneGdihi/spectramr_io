"""Float64 references of the two basis-set fits, written from their models: the residuals and their
Jacobians in NumPy, the optimum from ``scipy.optimize.least_squares``."""

import numpy as np
from _spectro_problems import DT, F0, PPM_CENTRE
from scipy.interpolate import BSpline
from scipy.optimize import least_squares


def turned(basis, shifts, widths, dt=DT):
    """``b_m(t) exp((2 pi i s_m - pi d_m) t)``."""
    t = dt * np.arange(basis.shape[1])
    s, d = np.asarray(shifts)[:, None], np.asarray(widths)[:, None]
    return basis * np.exp((2j * np.pi * s - np.pi * d) * t)


def bounded(residual, jacobian, start, k, reach=10.0, widest=20.0):
    """``least_squares`` inside the bounds of the fits."""
    low, high = np.full(len(start), -np.inf), np.full(len(start), np.inf)
    low[:k], low[k : 2 * k], high[k : 2 * k] = 0, -reach, reach
    low[2 * k : 3 * k], high[2 * k : 3 * k] = 0, widest
    start = np.clip(start, low + 1e-9, high - 1e-9)
    return least_squares(
        residual,
        start,
        jac=jacobian,
        bounds=(low, high),
        x_scale="jac",
        ftol=1e-15,
        xtol=1e-13,
        gtol=1e-13,
        max_nfev=300,
    )


class TimeFit:
    """QUEST: ``x = amplitudes, shifts, widths, phase``."""

    def __init__(self, y, basis, skip=0, dt=DT):
        self.y, self.basis, self.skip, self.dt = y, basis, skip, dt
        self.k = len(basis)

    def _split(self, r):
        r = r[..., self.skip :]
        return np.concatenate([r.real, r.imag], axis=-1)

    def _signals(self, x):
        k = self.k
        return np.exp(1j * x[-1]) * turned(self.basis, x[k : 2 * k], x[2 * k : 3 * k], self.dt)

    def residual(self, x):
        return self._split(x[: self.k] @ self._signals(x) - self.y)

    def jacobian(self, x):
        u, a = self._signals(x), x[: self.k, None]
        tu = self.dt * np.arange(u.shape[1]) * u
        rows = [u, 2j * np.pi * a * tu, -np.pi * a * tu, 1j * (x[: self.k] @ u)[None]]
        return self._split(np.concatenate(rows)).T

    def solve(self, start):
        """The optimum and the Cramer-Rao deviations; NaN for a broadening held at 0."""
        fit = bounded(self.residual, self.jacobian, start, self.k)
        free = np.ones(len(fit.x), bool)
        free[2 * self.k : 3 * self.k] = fit.x[2 * self.k : 3 * self.k] > 1e-6
        j = fit.jac[:, free]
        noise = 2 * fit.cost / (2 * (len(self.y) - self.skip) - free.sum())
        out = np.full(len(free), np.nan)
        out[free] = np.sqrt(np.diag(np.linalg.inv(j.T @ j)) * noise)
        return fit.x, out


class SpectrumFit:
    """``x = amplitudes, shifts, widths, phase, slope, splines`` in a ppm window of the zero-filled
    spectrum; the slope only with ``sd[2]``."""

    def __init__(self, y, basis, window, knots, smoothness=1.0, sd=(0.5, 1.0, 0.0), dt=DT, f0=F0):
        self.basis, self.k, self.dt, self.sd = basis, len(basis), dt, sd
        n = len(y)
        self.m = int(2 ** np.ceil(np.log2(2 * n)))
        ppm = PPM_CENTRE + np.fft.fftshift(np.fft.fftfreq(self.m, dt)) / f0
        self.keep = (ppm >= window[0]) & (ppm <= window[1])
        self.ppm = ppm[self.keep] - ppm[self.keep].mean()
        self.count = int(np.ceil((window[1] - window[0]) / knots)) + 3
        h = 1 / (self.count - 3)
        knot = h * np.arange(-3, self.count + 1)
        at = np.linspace(0, 1, self.keep.sum())
        self.splines = BSpline(knot, np.eye(self.count), 3)(at)
        rough = np.diff(np.eye(self.count), 2, axis=0)
        self.rough = rough * np.sqrt(smoothness * (self.splines**2).sum() / (rough**2).sum())
        self.effective = 2 * n * self.keep.sum() / self.m
        self.data, self.noise = self.rows(y), 0.0

    def rows(self, y):
        s = np.fft.fftshift(np.fft.fft(y, self.m, axis=-1), axes=-1)
        return s[..., self.keep] * np.sqrt(2 / self.m)

    def _phased(self, x):
        k = self.k
        return self.data * np.exp(-1j * (x[3 * k] + x[3 * k + 1] * self.ppm))

    def misfit(self, x):
        """The rows of the data's residual, then those of the smoothness."""
        k, beta = self.k, x[3 * self.k + 2 :]
        u = self.rows(turned(self.basis, x[k : 2 * k], x[2 * k : 3 * k], self.dt)).real
        r = x[:k] @ u + self.splines @ beta - self._phased(x).real
        return r, self.rough @ beta

    def _priors(self):
        k, mean = self.k, np.eye(self.k) - 1 / self.k
        out = np.zeros((2 * k + 1, 3 * k + 2 + self.count))
        out[:k, k : 2 * k] = mean / self.sd[0]
        out[k : 2 * k, 2 * k : 3 * k] = mean / self.sd[1]
        out[2 * k, 3 * k + 1] = 1 / self.sd[2] if self.sd[2] else 0.0
        return np.sqrt(self.noise) * out

    def residual(self, x):
        return np.concatenate([*self.misfit(x), self._priors() @ x])

    def jacobian(self, x):
        k, a = self.k, x[: self.k, None]
        w = turned(self.basis, x[k : 2 * k], x[2 * k : 3 * k], self.dt)
        tu = self.rows(self.dt * np.arange(w.shape[1]) * w)
        turn = 1j * self._phased(x)
        columns = [self.rows(w), 2j * np.pi * a * tu, -np.pi * a * tu, [turn, self.ppm * turn]]
        top = np.hstack([np.concatenate(columns).real.T, self.splines])
        smooth = np.hstack([np.zeros((len(self.rough), 3 * k + 2)), self.rough])
        return np.concatenate([top, smooth, self._priors()])

    def solve(self, start):
        """The optimum, the deviations and the fitted baseline. The priors weigh against the noise
        variance, so the fit is repeated until that no longer changes."""
        free = np.ones(len(start), bool)
        free[3 * self.k + 1] = self.sd[2] > 0
        x = np.array(start, float)

        def whole(v):
            x[free] = v
            return x

        before = np.inf
        for _ in range(50):
            self.noise = sum((r**2).sum() for r in self.misfit(x)) / self.effective
            if abs(self.noise - before) <= 1e-12 * self.noise:
                break
            before = self.noise
            fit = bounded(
                lambda v: self.residual(whole(v)),
                lambda v: self.jacobian(whole(v))[:, free],
                x[free],
                self.k,
            )
            whole(fit.x)
        j = self.jacobian(x)[:, free]
        out = np.zeros(len(x))
        rr = (self.misfit(x)[0] ** 2).sum()
        out[free] = np.sqrt(np.diag(np.linalg.inv(j.T @ j)) * rr / (self.effective - free.sum()))
        return x, out, self.splines @ x[3 * self.k + 2 :]

    def spread(self, x, sigma):
        """The standard deviation of the solution over white noise of ``sigma`` per real part, to
        first order about ``x`` without its priors."""
        j, k = self.jacobian(x), self.k
        free = np.arange(len(x)) != 3 * k + 1
        top = j[: len(self.data), free]
        turn = np.exp(-1j * x[3 * k])
        unit = self.rows(np.eye(len(self.basis[0])))
        response = np.hstack([(turn * unit).real.T, (1j * turn * unit).real.T])
        out = np.zeros(len(x))
        solved = np.linalg.solve(j[:, free].T @ j[:, free], top.T @ response)
        out[free] = sigma * np.linalg.norm(solved, axis=1)
        return out
