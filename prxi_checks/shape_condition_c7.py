"""Exact check of the shape condition for c = 7 (SI Section S19).
H_c(r): probability that two given vertices of G(c, r) are connected, built from the
connected-graph recursion with exact rationals. Writes (1-r)H_c'(r) in the Bernstein basis of
degree M = C(c,2) and checks that the differences Delta q_m change sign once, from + to -
(Corollary 'Coefficient certificate'). An exact Sturm count of the zeros of
G_c = (1-r)H_c'' - H_c' in (0,1) is a second check."""
import sys
from math import comb
import sympy as sp
c = int(sys.argv[1]) if len(sys.argv) > 1 else 7
r = sp.symbols("r")
C = {1: sp.Integer(1)}
for k in range(2, c + 1):
    C[k] = sp.expand(1 - sum(comb(k - 1, j - 1) * C[j] * (1 - r) ** (j * (k - j)) for j in range(1, k)))
H = sp.expand(sum(comb(c - 2, k - 2) * C[k] * (1 - r) ** (k * (c - k)) for k in range(2, c + 1)))
M = comb(c, 2)
P = sp.Poly(sp.expand((1 - r) * sp.diff(H, r)), r)
# Bernstein coefficients of a degree-M polynomial: q_m = sum_{i<=m} C(m,i)/C(M,i) * a_i
a = [P.coeff_monomial(r ** i) for i in range(M + 1)]
q = [sum(sp.Rational(comb(m, i), comb(M, i)) * a[i] for i in range(m + 1)) for m in range(M + 1)]
dq = [q[m + 1] - q[m] for m in range(M)]
signs = [int(sp.sign(x)) for x in dq if x != 0]
changes = sum(1 for s, t in zip(signs, signs[1:]) if s != t)
print(f"c = {c}, M = {M}")
for m, x in enumerate(dq):
    print(f"  Delta q_{m:<2d} = {str(x):>28s}  ~ {float(x): .6e}")
print("sign changes among nonzero Delta q:", changes, "| first sign", signs[0], "| last sign", signs[-1])
G = sp.Poly(sp.expand((1 - r) * sp.diff(H, r, 2) - sp.diff(H, r)), r)
n01 = G.count_roots(0, 1) - (1 if G.eval(0) == 0 else 0) - (1 if G.eval(1) == 0 else 0)
print("exact Sturm count of zeros of G_c in (0,1):", n01, "| G_c(0) =", G.eval(0), "| 2c-5 =", 2 * c - 5)
ok = changes == 1 and signs[0] > 0 and signs[-1] < 0
print("shape condition holds for c =", c, ":", ok)
