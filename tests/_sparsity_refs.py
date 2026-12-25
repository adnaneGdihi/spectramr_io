"""Float64 NumPy references of the ``sparsity`` lane, each from the definition of its method and none
from the library: the frames as filters in space, the convex problem by primal-dual steps with a
certificate, dictionary learning by least squares."""

from math import comb

import numpy as np


def daubechies(p):
    """The analysis low-pass of ``p`` vanishing moments from its half-band polynomial: the roots
    inside the unit circle (Daubechies 1988)."""
    half = np.roots([comb(p - 1 + k, k) for k in range(p)][::-1])
    h = np.array([1.0 + 0j])
    for y in half:
        pair = np.roots([1, 4 * y - 2, 1])
        h = np.convolve(h, [1, -pair[abs(pair) < 1][0]])
    for _ in range(p):
        h = np.convolve(h, [1, 1])
    return (h.real * 2**0.5 / h.real.sum())[::-1]


def taps(name):
    """``(position, low, high)`` of a wavelet in the library's convention: a tap reads ``x[r + p]``."""
    dec = daubechies({"haar": 1, "db2": 2, "db4": 4}[name])
    n = len(dec)
    return np.arange(n) + 1 - n // 2, dec[::-1] / 2**0.5, dec * (-1.0) ** np.arange(n) / 2**0.5


def cascade(name, levels, high=False):
    """``{position: value}`` of ``levels`` low-passes a trous, with ``high`` the last one the high."""
    at, low, detail = taps(name)
    out = {0: 1.0}
    for level in range(levels):
        f = detail if high and level == levels - 1 else low
        grown = {}
        for p, v in out.items():
            for q, w in zip(at, f, strict=True):
                r = p + 2**level * int(q)
                grown[r] = grown.get(r, 0.0) + v * w
        out = grown
    return out


def sheared(first, across, smooth, k, d):
    """``{(along 2, along 1): value}``: the low-pass ``across`` as a line of deltas, its row ``p``
    moved by ``k p / 2^d`` through the interpolation filter ``smooth``, times ``first`` along 1."""
    line = {}
    for p, v in across.items():
        for a, x in smooth.items():
            for b, y in smooth.items():
                at = k * p + a - b
                if at % 2**d == 0:
                    key = (p, at // 2**d)
                    line[key] = line.get(key, 0.0) + 2**d * v * x * y
    out = {}
    for (p, q), v in line.items():
        for r, w in first.items():
            out[p, q + r] = out.get((p, q + r), 0.0) + v * w
    return out


def multiplier(kernel, h, w):
    """The DFT multiplier, corner first, of ``u[r] = sum_p kernel[p] x[r + p]`` on the torus."""
    a = np.zeros((h, w))
    for (p, q), v in kernel.items():
        a[-p % h, -q % w] += v
    return np.fft.fft2(a)


def undecimated(name, levels, h, w):
    def product(a, b):
        return {(p, q): v * u for p, v in a.items() for q, u in b.items()}

    low = cascade(name, levels)
    out = [product(low, low)]
    for j in range(1, levels + 1):
        a, b = cascade(name, j, True), cascade(name, j)
        out += [product(a, b), product(b, a), product(a, a)]
    return np.stack([multiplier(k, h, w) for k in out])


def shearlets(name, levels, h, w, transposed=False):
    low = cascade(name, levels)
    out = [{(p, q): v * u for p, v in low.items() for q, u in low.items()}]
    for j in range(levels):
        d = -(-(j + 1) // 2)
        first, across = cascade(name, levels - j, True), cascade(name, levels - j // 2)
        smooth = cascade(name, d)
        for cone in (0, 1):
            for k in range(-(2**d) + cone, 2**d + 1 - cone):
                f = sheared(first, across, smooth, k, d)
                turn = cone == (0 if transposed else 1)
                out.append({(q, p): v for (p, q), v in f.items()} if turn else f)
    return np.stack([multiplier(k, h, w) for k in out])


def weighted(m):
    """The bands of the penalty: scaled to an upper frame bound of 1, each times its filter's norm,
    the coarse one left out."""
    m = m / np.sqrt((abs(m) ** 2).sum(0).max())
    size = np.sqrt((abs(m) ** 2).mean((-2, -1)))
    return (m * size[:, None, None])[1:]


class Convex:
    """``1/2 ||M F S x - y||^2 + lam ||K x||_1`` of one image in complex128."""

    def __init__(self, k, maps, mask, m, lam):
        self.maps, self.mask, self.m, self.lam = maps, mask, m, lam
        self.y = mask * k
        self.b = self.adjoint(self.y)

    def forward(self, x):
        z = np.fft.ifftshift(self.maps * x, axes=(-2, -1))
        return self.mask * np.fft.fftshift(np.fft.fft2(z, norm="ortho"), axes=(-2, -1))

    def adjoint(self, y):
        z = np.fft.ifftshift(self.mask * y, axes=(-2, -1))
        z = np.fft.fftshift(np.fft.ifft2(z, norm="ortho"), axes=(-2, -1))
        return (self.maps.conj() * z).sum(0)

    def analyse(self, x):
        return np.fft.ifft2(self.m * np.fft.fft2(x))

    def synthesise(self, u):
        return np.fft.ifft2((self.m.conj() * np.fft.fft2(u)).sum(0))

    def objective(self, x):
        r = self.forward(x) - self.y
        return 0.5 * (abs(r) ** 2).sum() + self.lam * abs(self.analyse(x)).sum()

    def dual(self, u):
        """The least value of ``1/2 ||A x - y||^2 + Re <K x, u>``, a lower bound of the minimum."""
        n = self.b.size
        eye = np.eye(n).reshape(n, *self.b.shape)
        normal = np.stack([self.adjoint(self.forward(e)).ravel() for e in eye], 1)
        d = (self.b - self.synthesise(u)).ravel()
        fit = np.linalg.solve(normal, d)
        return 0.5 * (abs(self.y) ** 2).sum() - 0.5 * np.vdot(d, fit).real

    def solve(self, iterations):
        lip = (abs(self.maps) ** 2).sum(0).max()
        sigma = lip / 2 / (abs(self.m) ** 2).sum(0).max()
        tau = 0.99 / (lip / 2 + sigma * (abs(self.m) ** 2).sum(0).max())
        x, u = self.b / lip, np.zeros(self.m.shape, complex)
        for _ in range(iterations):
            new = x - tau * (self.adjoint(self.forward(x)) - self.b + self.synthesise(u))
            u = u + sigma * self.analyse(2 * new - x)
            u = u / np.maximum(abs(u) / self.lam, 1)
            x = new
        return x, u


def cosines(side, atoms):
    m = round(atoms**0.5)
    d = np.cos(np.pi * (np.arange(side)[:, None] + 0.5) * np.arange(m) / m)
    d[:, 1:] -= d[:, 1:].mean(0)
    d /= np.linalg.norm(d, axis=0)
    return np.kron(d, d)


def pursuit(d, y, sparsity, floor):
    """Orthogonal matching pursuit of the columns of ``y``, each fit by ``lstsq``."""
    codes = np.zeros((d.shape[1], y.shape[1]), complex)
    for r in range(y.shape[1]):
        left, chosen, fit = y[:, r], [], None
        while len(chosen) < sparsity and np.vdot(left, left).real > floor:
            c = abs(d.conj().T @ left)
            c[chosen] = -1
            chosen.append(int(c.argmax()))
            fit = np.linalg.lstsq(d[:, chosen], y[:, r], rcond=None)[0]
            left = y[:, r] - d[:, chosen] @ fit
        if chosen:
            codes[chosen, r] = fit
    return codes


def dlmri(k, maps, mask, patch, atoms, sparsity, nu, error=0.0, max_iter=2, dictionary_iter=1):
    """One image. Returns it and the dictionary."""
    h, w = k.shape[-2:]
    a = Convex(k, maps, mask, None, 0.0)
    eye = np.eye(h * w).reshape(-1, h, w)
    normal = np.stack([a.adjoint(a.forward(e)).ravel() for e in eye], 1)
    lip = (abs(maps) ** 2).sum(0).max()
    start, lam = a.b / lip, nu / lip
    floor = (error * abs(start).max()) ** 2 * patch**2
    x, d = start, cosines(patch, atoms).astype(complex)
    offsets = [(i, j) for i in range(patch) for j in range(patch)]

    def cut(x):
        return np.stack([np.roll(x, (-i, -j), (0, 1)).ravel() for i, j in offsets])

    for _ in range(max_iter):
        y = cut(x)
        for _ in range(dictionary_iter):
            c = pursuit(d, y, sparsity, floor)
            new = y @ np.linalg.pinv(c, rcond=1e-8)
            size = np.linalg.norm(new, axis=0)
            d = np.where(size > 1e-10, new / np.where(size > 1e-10, size, 1), d)
        p = d @ pursuit(d, y, sparsity, floor)
        mean = sum(
            np.roll(row.reshape(h, w), o, (0, 1)) for row, o in zip(p, offsets, strict=True)
        ) / len(offsets)
        rhs = (mean + lam * a.b).ravel()
        x = np.linalg.solve(np.eye(h * w) + lam * normal, rhs).reshape(h, w)
    return x, d
