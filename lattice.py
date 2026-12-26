"""The model of Qi, Wu and Zhang: Bloch vector, and the Hamiltonian on a torus with disorder and a twist."""
import numpy as np

SIG = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)


def ent(l):
    return -(l * np.log(l) + (1 - l) * np.log(1 - l)).sum()


def dvec(kx, ky, m):
    return np.array([np.sin(kx), np.sin(ky), m + np.cos(kx) + np.cos(ky)])


def ham(Lx, Ly, m, W, rng, th):
    """Disorder: independent uniform numbers in [-W/2, W/2] times the identity and times sigma_z on every site. th: twist in y."""
    H = np.zeros((2 * Lx * Ly, 2 * Lx * Ly), complex)
    sx, sy, sz = SIG

    def ix(x, y):
        return 2 * ((x % Lx) * Ly + (y % Ly))
    for a in range(Lx):
        for b in range(Ly):
            i = ix(a, b)
            H[i:i + 2, i:i + 2] += m * sz + W * (rng.random() - .5) * np.eye(2) + W * (rng.random() - .5) * sz
            for j, hop in ((ix(a + 1, b), (sz - 1j * sx) / 2), (ix(a, b + 1), (sz - 1j * sy) / 2 * (np.exp(1j * th) if b == Ly - 1 else 1))):
                H[j:j + 2, i:i + 2] += hop
                H[i:i + 2, j:j + 2] += hop.conj().T
    return H
