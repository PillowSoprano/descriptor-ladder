"""Tabulate the limiting density [Psi_c(theta)]_+ for figures/fig7_psi.dat.
Usage: python psi_dat.py OUTFILE [c]"""
import sys
import numpy as np
from math import comb

def conn(k, r):
    C = [0, 1.0]
    for m in range(2, k + 1):
        C.append(1 - sum(comb(m - 1, j - 1) * C[j] * (1 - r) ** (j * (m - j)) for j in range(1, m)))
    return C

def H(c, r):
    C = conn(c, r)
    return sum(comb(c - 2, k - 2) * C[k] * (1 - r) ** (k * (c - k)) for k in range(2, c + 1))

def K(c, r):
    C = conn(c, r)
    return sum(comb(c, k) * C[k] * (1 - r) ** (k * (c - k)) for k in range(1, c + 1))

def psi(theta, c=7):
    u = 1.0
    for _ in range(5000):
        u = H(c, 1 - np.exp(-theta ** 2 * u))
    r = 1 - np.exp(-theta ** 2 * u)
    mu = comb(c, 2) * theta ** 2
    return 2 * (K(c, r) - c + mu / 2 - mu / 2 * (1 - u) ** 2), u

if __name__ == "__main__":
    out = sys.argv[1]
    c = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    with open(out, "w") as f:
        f.write("theta psi\n")
        for t in np.round(np.arange(0.40, 1.6001, 0.005), 3):
            p, _ = psi(t, c)
            f.write(f"{t} {max(p, 0):.5f}\n")
