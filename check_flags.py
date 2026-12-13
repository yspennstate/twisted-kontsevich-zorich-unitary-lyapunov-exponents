"""Finite-dimensional checks of equations (1)–(3) in Twisted_Spectrum.tex.

Run with Python 3 and NumPy. These checks test algebra, not any limit theorem.
"""
from itertools import combinations
import numpy as np

rng = np.random.default_rng(20261213)


def adj(x):
    return x.conj().T


def unitary(n):
    g = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(g)
    return q @ np.diag(np.diag(r) / np.abs(np.diag(r)))


def logdet(g):
    if not g.size:
        return 0.0
    sign, logabs = np.linalg.slogdet(g)
    assert abs(sign - 1) < 1e-9
    return float(logabs)


def check(n, trial):
    eye = np.eye(n)
    left, right = unitary(n), unitary(n)
    speeds = np.sort(rng.uniform(0, 1.7, n))[::-1]
    speeds[trial % (n + 1):] = 0
    b = left @ np.diag(np.tanh(speeds)) @ adj(right)
    g = (eye - b) @ np.linalg.solve(eye - adj(b) @ b, eye - adj(b))
    # Independent computation in singular frames, with both signs of the boost.
    plus = (adj(right) - adj(left)) / 2
    minus = (adj(right) + adj(left)) / 2
    raw = adj(plus) @ np.diag(np.exp(2 * speeds)) @ plus
    raw += adj(minus) @ np.diag(np.exp(-2 * speeds)) @ minus
    inv = np.linalg.inv(eye - b)
    gi = inv + adj(inv) - eye
    err = [np.max(abs(g - raw)), np.max(abs(gi @ g - eye))]
    for k in range(n):
        quotient = (logdet(g) - logdet(g[:k, :k])) / 2
        err.append(abs(quotient + logdet(gi[k:, k:]) / 2))
        assert abs(quotient) <= (n - k) * speeds[0] + 1e-9
        overlap = abs(np.linalg.det(plus[:k, :k]))
        loss = speeds[:k].sum() - logdet(g[:k, :k]) / 2
        assert loss >= -1e-9
        assert overlap < 1e-16 or loss <= -np.log(overlap) + 1e-9
    return max(err)


def curvature(n, trial):
    # Check (1) by differencing the actual exterior metric at the origin.
    d = unitary(n) @ np.diag(rng.uniform(0.2, 0.85, n)) @ unitary(n)
    idx = np.array(list(combinations(range(2*n), n)))

    def exterior(h):
        minors = h[idx[:, None, :, None], idx[None, :, None, :]]
        return np.linalg.det(minors)

    def metric(z):
        v = np.vstack((np.eye(n), z * d))
        j = np.diag([1.] * n + [-1.] * n)
        proj = v @ np.linalg.solve(adj(v) @ j @ v, adj(v) @ j)
        return j @ (2 * proj - np.eye(2*n))

    m = len(idx)
    w = unitary(m)[:, :1 + trial % m]
    p = w @ adj(w)
    nil = np.zeros((2*n, 2*n), dtype=complex)
    nil[n:, :n] = d
    # The derivative of the exterior representation by a Fourier coefficient.
    roots = np.exp(2j * np.pi * np.arange(n+1)/(n+1))
    t = sum(exterior(np.eye(2*n) + z * nil) / z for z in roots)/(n+1)
    predicted = sum(np.linalg.norm((np.eye(m) - p) @ op @ p)**2 for op in (t, adj(t)))

    def estimate(step):
        means = [logdet(adj(w) @ exterior(metric(step * z)) @ w) / 2
                 for z in (1., 1j, -1., -1j)]
        return (np.mean(means) - logdet(adj(w) @ w)/2) / step**2

    observed = (4 * estimate(0.002) - estimate(0.004)) / 3
    return abs(predicted - observed)


def stress_phase():
    # An invertible graph can have a constant compressed inverse if phase
    # invariance is dropped. This is a control example from review note 36.
    w = 0.41j
    b = np.array([[0, w], [w, -(w**2)]])
    assert np.linalg.norm(b, 2) < 1 and np.linalg.matrix_rank(b) == 2
    assert abs(np.linalg.inv(np.eye(2) - b)[1, 1] - 1) < 1e-12
    assert abs(np.linalg.inv(np.eye(2) + b)[1, 1] - 1) > 1e-3


if __name__ == "__main__":
    errors = [check(n, trial) for n in range(1, 9) for trial in range(100)]
    stress_phase()
    assert max(errors) < 1e-9
    print(f"{len(errors)} matrices, 3600 flag dimensions, maximum residual {max(errors):.3g}")
    residual = max(curvature(n, trial) for n in (1, 2, 3) for trial in range(20))
    assert residual < 1e-7
    print(f"60 exterior curvature checks, maximum residual {residual:.3g}")
    print("Phase control passed.")
