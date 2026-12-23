"""float64 NumPy versions of ``nlinv_temporal``, ``enlive`` and ``jsense``, written from their
definitions; no code of ours runs here."""

import numpy as np
from numpy.polynomial.legendre import legval


def transform(x, inverse=False):
    op = np.fft.ifft2 if inverse else np.fft.fft2
    return np.fft.fftshift(op(np.fft.ifftshift(x, (-2, -1)), norm="ortho"), (-2, -1))


def root_sum_squares(x, axis=0):
    return np.sqrt((np.abs(x) ** 2).sum(axis))


def cg(apply, b, x, tol, iterations, reorthogonalise=False):
    """CG on ``apply(x) = b`` from ``x``, to ``||r|| <= tol ||b||``."""
    r = b - apply(x) if x.any() else b.copy()
    x, p, rr, seen = x.copy(), r.copy(), np.vdot(r, r).real, []
    stop = tol**2 * np.vdot(b, b).real
    for _ in range(iterations):
        if rr <= stop:
            break
        seen.append(r / np.sqrt(rr))
        q = apply(p)
        step = rr / np.vdot(p, q).real
        x, r = x + step * p, r - step * q
        if reorthogonalise:
            for v in seen:
                r = r - np.vdot(v, r) * v
        new = np.vdot(r, r).real
        p, rr = r + new / rr * p, new
    return x


def gauss_newton(y, mask, u, about, steps, q=0.5, after=lambda u: u):
    """NLINV's steps on ``u (S, 1 + C, H, W)``, image and ``c^`` per map set, the coil maps being
    ``c = F^H (w c^)``; ``y (C, H, W)`` is masked and scaled."""
    h, w = y.shape[-2:]
    rows, cols = ((np.arange(n) - n // 2) / n for n in (h, w))
    weight = (1 + 220.0 * (rows[:, None] ** 2 + cols[None] ** 2)) ** -16.0
    for n in range(steps):
        alpha = q**n
        rho, c = u[:, :1], transform(weight * u[:, 1:], True)

        def jacobian(d):
            dc = transform(weight * d[:, 1:], True)
            return mask * transform((d[:, :1] * c + rho * dc).sum(0))

        def adjoint(r):
            z = transform(mask * r, True)
            by_image = (c.conj() * z).sum(1, keepdims=True)
            return np.concatenate([by_image, weight * transform(rho.conj() * z)], 1)

        b = adjoint(y - mask * transform((rho * c).sum(0))) - alpha * (u - about)

        def normal(p):
            return adjoint(jacobian(p)) + alpha * p

        u = after(u + cg(normal, b, np.zeros_like(u), 0.1, 30, reorthogonalise=True))
    return u


def split(u, scale):
    """Per set, the image ``rho sqrt(sum |c|^2)`` in the data's units and the maps over that root."""
    h, w = u.shape[-2:]
    rows, cols = ((np.arange(n) - n // 2) / n for n in (h, w))
    weight = (1 + 220.0 * (rows[:, None] ** 2 + cols[None] ** 2)) ** -16.0
    c = transform(weight * u[:, 1:], True)
    root = root_sum_squares(c, 1)
    return u[:, 0] * root / scale, c / root[:, None]


def temporal(y, mask, damping=0.9, steps=8):
    """Uecker's frame-by-frame NLINV, ``y (T, C, H, W)`` and ``mask (T, H, W)``: each frame starts
    at and is penalised about ``damping`` times the one before; one scale for the series."""
    y = y * mask[:, None]
    scale = 100 * np.sqrt(len(y)) / np.linalg.norm(y)
    u, images = None, []
    for data, m in zip(y * scale, mask, strict=True):
        about = np.zeros((1, 1 + data.shape[0], *data.shape[1:]), complex)
        start = about.copy()
        if u is None:
            start[:, 0] = 1
        else:
            about = damping * u
            start = about.copy()
        u = gauss_newton(data, m, start, about, steps)
        images.append(split(u, scale)[0][0])
    return np.stack(images)


def enlive(y, mask, sets=2, steps=8, q=0.5):
    """ENLIVE: the sets' images start at 1, a ramp along the columns and one along the rows, and
    after every step each set's ``c^`` is made orthogonal to the earlier ones."""
    h, w = y.shape[-2:]
    scale = 100 / np.linalg.norm(y * mask)
    cols, rows = (2 * np.arange(n) / (n - 1) - 1 for n in (w, h))
    u = np.zeros((sets, 1 + y.shape[0], h, w), complex)
    for m, start in enumerate([np.ones((h, w)), np.tile(cols, (h, 1)), rows[:, None]][:sets]):
        u[m, 0] = start

    def orthogonal(u):
        kept = []
        for m in range(1, sets):
            kept.append(u[m - 1, 1:] / np.linalg.norm(u[m - 1, 1:]))
            for v in kept:
                u[m, 1:] -= np.vdot(v, u[m, 1:]) * v
        return u

    u = gauss_newton(y * mask * scale, mask, u, 0 * u, steps, q, orthogonal)
    return split(u, scale)


def jsense(y, mask, order=5, outer=8, centre=24, ridge=1e-7, cg_iter=8, cg_tol=1e-4):
    """Image and polynomial coil maps by alternating least squares, ``y (C, H, W)``. Returns the
    image ``x rss(maps)`` and the maps over their rss after every outer iteration."""
    coils, h, w = y.shape
    y = y * mask
    window = [
        (np.arange(n) + centre // 2 >= n // 2) & (np.arange(n) < n // 2 + (centre + 1) // 2)
        for n in (h, w)
    ]
    low = transform(y * np.outer(*window), True)
    total = low.sum(0)
    maps = low / root_sum_squares(low) * (total.conj() / np.abs(total))
    rows, cols = (2 * np.arange(n) / n - 1 for n in (h, w))
    unit = np.eye(order + 1)
    phi = np.stack(
        [
            np.outer(legval(rows, unit[a]), legval(cols, unit[b]))
            for a in range(order + 1)
            for b in range(order + 1 - a)
        ]
    )
    x, history = np.zeros((h, w), complex), []
    for step in range(outer):
        if step:
            z = (mask * transform(phi * x)).reshape(len(phi), -1)
            gram = z.conj() @ z.T
            load = ridge * np.linalg.norm(gram) / len(phi)
            fit = np.linalg.solve(gram + load * np.eye(len(phi)), z.conj() @ y.reshape(coils, -1).T)
            maps = np.tensordot(fit.T, phi, 1)
        b = (maps.conj() * transform(y, True)).sum(0)

        def normal(v, maps=maps):
            return (maps.conj() * transform(mask * transform(maps * v), True)).sum(0)

        x = cg(normal, b, x, cg_tol, cg_iter)
        root = root_sum_squares(maps)
        history.append((x * root, maps / root))
    return history
