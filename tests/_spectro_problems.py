"""Simulated proton spectra: metabolite signals from a density-matrix simulation of a hard 90 degree
pulse and acquisition. Chemical shifts (ppm) and couplings (Hz) are those of Govindaraju et al.,
NMR Biomed 13:129 (2000), as FID-A's metabolite files state them."""

import numpy as np

F0 = 123.2
PPM_CENTRE = 4.65
DT = 5e-4

#: ``name: [(shifts, {(i, j): J}, copies), ...]``, one entry per spin system that is not coupled to
#: the others.
SPINS = {
    "NAA": [
        ([2.008], {}, 3),
        ([4.3817, 2.6727, 2.4863], {(0, 1): 3.861, (0, 2): 9.821, (1, 2): -15.592}, 1),
    ],
    "Cr": [([3.027], {}, 3), ([3.913], {}, 2)],
    "PCh": [([3.208], {}, 9)],
    "Glu": [
        (
            [3.7433, 2.0375, 2.1200, 2.3378, 2.3520],
            {
                (0, 1): 7.331,
                (0, 2): 4.651,
                (1, 2): -14.849,
                (1, 3): 6.413,
                (1, 4): 8.406,
                (2, 3): 8.478,
                (2, 4): 6.875,
                (3, 4): -15.915,
            },
            1,
        )
    ],
    "Ins": [
        (
            [3.5217, 4.0538, 3.5217, 3.6144, 3.2690, 3.6144],
            {
                (0, 1): 2.889,
                (0, 5): 9.998,
                (1, 2): 3.006,
                (2, 3): 9.997,
                (3, 4): 9.485,
                (4, 5): 9.482,
            },
            1,
        )
    ],
    "Lac": [([4.0974, 1.3142, 1.3142, 1.3142], {(0, 1): 6.933, (0, 2): 6.933, (0, 3): 6.933}, 1)],
}


def spin_system(shifts, couplings, n, dt, f0=F0):
    """``Tr(I+ rho(t))`` of spins 1/2 under the full (strongly coupled) Hamiltonian, a proton one."""
    size = len(shifts)
    half = {
        "x": np.array([[0, 0.5], [0.5, 0]], complex),
        "y": np.array([[0, -0.5j], [0.5j, 0]]),
        "z": np.diag([0.5, -0.5]).astype(complex),
    }

    def spin(axis, i):
        out = np.eye(1)
        for j in range(size):
            out = np.kron(out, half[axis] if i == j else np.eye(2))
        return out

    ops = {a: [spin(a, i) for i in range(size)] for a in "xyz"}
    h = sum((s - PPM_CENTRE) * f0 * z for s, z in zip(shifts, ops["z"], strict=True))
    for (i, j), coupling in couplings.items():
        h = h + coupling * sum(ops[a][i] @ ops[a][j] for a in "xyz")
    energy, v = np.linalg.eigh(h)
    turned = v.conj().T @ sum(ops["x"]) @ v
    detect = v.conj().T @ sum(x + 1j * y for x, y in zip(ops["x"], ops["y"], strict=True)) @ v
    weight = turned * detect.T
    # rho_ab(t) = rho_ab exp(-2 pi i (E_a - E_b) t)
    f = energy[None, :] - energy[:, None]
    keep = np.abs(weight) > 1e-9
    t = dt * np.arange(n)
    signal = np.exp(2j * np.pi * np.outer(t, f[keep])) @ weight[keep]
    return signal * 2.0 ** (2 - size)


def metabolites(names, n=1024, dt=DT, width=1.0, f0=F0):
    """The basis ``(K, n)`` complex128, lines of ``width`` Hz."""
    decay = np.exp(-np.pi * width * dt * np.arange(n))
    rows = [
        sum(copies * spin_system(s, j, n, dt, f0) for s, j, copies in SPINS[name]) for name in names
    ]
    return np.array(rows) * decay


def mixture(basis, amounts, shifts, widths, phase, dt=DT):
    """``exp(i phase) sum_m a_m b_m exp((2 pi i s_m - pi d_m) t)`` of voxels ``(K, V)``, ``(n, V)``."""
    t = dt * np.arange(basis.shape[1])[:, None]
    out = 0
    for m, b in enumerate(basis):
        out = out + amounts[m] * b[:, None] * np.exp(
            (2j * np.pi * shifts[m] - np.pi * widths[m]) * t
        )
    return out * np.exp(1j * np.asarray(phase))


def macromolecules(n, dt=DT, f0=F0):
    """A smooth background: broad Gaussian lines at 0.9 to 3.8 ppm."""
    t = dt * np.arange(n)
    out = np.zeros(n, complex)
    for ppm, a, width in ((0.9, 5, 25), (1.4, 4, 30), (2.05, 6, 35), (3.0, 4, 35), (3.8, 4, 40)):
        # width: the full width at half maximum of the line, Hz
        g = np.pi * width / (2 * np.sqrt(np.log(2)))
        out += a * np.exp(2j * np.pi * (ppm - PPM_CENTRE) * f0 * t - (g * t) ** 2)
    return out


def noise(shape, sigma, seed):
    """Complex white noise, ``sigma`` per real part."""
    rng = np.random.default_rng(seed)
    return sigma * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def fitter(methods):
    """``fit(solve, name, y (N, V), basis (M, N), **options)`` at the dwell time ``DT``, over the
    options ``methods[name]``."""

    def fit(solve, name, y, basis, **kw):
        arrays = {"basis": np.asarray(basis, np.complex64)}
        kw = {"dt": DT, **methods[name], **kw}
        return solve(name, np.asarray(y, np.complex64)[:, None], arrays, **kw)

    return fit
