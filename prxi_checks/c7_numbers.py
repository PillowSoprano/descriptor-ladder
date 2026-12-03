"""Numerical thresholds for c = 7 from the closed forms (SI Section S19)."""
import mpmath as mp
from math import comb
mp.mp.dps = 40
c = 7
def conn(k, r):
    C = [0, mp.mpf(1)]
    for m in range(2, k + 1):
        C.append(1 - sum(comb(m - 1, j - 1) * C[j] * (1 - r) ** (j * (m - j)) for j in range(1, m)))
    return C
H = lambda r: (lambda C: sum(comb(c - 2, k - 2) * C[k] * (1 - r) ** (k * (c - k)) for k in range(2, c + 1)))(conn(c, r))
K = lambda r: (lambda C: sum(comb(c, k) * C[k] * (1 - r) ** (k * (c - k)) for k in range(1, c + 1)))(conn(c, r))
Hp = lambda r: mp.diff(H, r)
def ustar(th):
    u = mp.mpf(1)
    for _ in range(4000):
        u = H(1 - mp.e ** (-th ** 2 * u))
    return u
def psi(th, u=None):
    u = ustar(th) if u is None else u
    r = 1 - mp.e ** (-th ** 2 * u); mu = comb(c, 2) * th ** 2
    return 2 * (K(r) - c + mu / 2 - mu / 2 * (1 - u) ** 2)
# theta_peel^2 = min_r -log(1-r)/H(r)
rmin = mp.findroot(lambda r: mp.diff(lambda s: -mp.log(1 - s) / H(s), r), 0.6)
tpeel = mp.sqrt(-mp.log(1 - rmin) / H(rmin))
tmax = mp.findroot(lambda t: psi(t), 0.7264)
print("theta_peel(7) =", mp.nstr(tpeel, 12), " theta_Max(7) =", mp.nstr(tmax, 12))
# surplus at the peeling point on the positive branch: u_* at theta_peel is the tangency point
up = H(rmin)  # at the peeling point the positive branch is born at r = rmin, u = H(rmin)
print("u_* at theta_peel =", mp.nstr(up, 10), " Psi_7(theta_peel^+) =", mp.nstr(psi(tpeel, up), 10))
worst = None
for i in range(1, 400):
    th = tpeel + (mp.mpf("1.6") - tpeel) * i / 400
    u = ustar(th); r = 1 - mp.e ** (-th ** 2 * u)
    d = Hp(r) * th ** 2 * mp.e ** (-th ** 2 * u)
    worst = d if worst is None or d > worst[0] else worst
    worst = (d, th) if not isinstance(worst, tuple) else (max(worst[0], d), th if d >= worst[0] else worst[1])
print("max F'_theta(u_*) on 399 points of (theta_peel, 1.6]:", mp.nstr(worst[0], 8), "at theta", mp.nstr(worst[1], 6))
