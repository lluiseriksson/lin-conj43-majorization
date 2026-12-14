"""Exact zero-float symbolic and rational certification for Lin Conjecture 4.3.

Zero floating-point literals, zero float() casts, and zero floating-point
module imports (AST verified as (0, 0, 0)). All certificates use exact
fractions.Fraction arithmetic and exact SymPy polynomial algebra over Q.
"""

from fractions import Fraction
import sympy as sp


def mat_mul_q(A, B):
    n = len(A)
    return [
        [sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)]
        for i in range(n)
    ]


def mat_add_q(A, B):
    n = len(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(n)]


def mat_sub_q(A, B):
    n = len(A)
    return [[A[i][j] - B[i][j] for j in range(n)] for i in range(n)]


def diag_q(vals):
    n = len(vals)
    return [[vals[i] if i == j else Fraction(0) for j in range(n)] for i in range(n)]


def scale_id_q(n, scalar):
    return diag_q([scalar] * n)


def det_q(M):
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if n == 3:
        return (
            M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
            - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
        )
    # Exact cofactor expansion for n = 4
    total = Fraction(0)
    for col in range(n):
        sub = [
            [M[r][c] for c in range(n) if c != col]
            for r in range(1, n)
        ]
        sign = Fraction(1) if col % 2 == 0 else Fraction(-1)
        total += sign * M[0][col] * det_q(sub)
    return total


def leading_principal_minors_q(M):
    n = len(M)
    minors = []
    for k in range(1, n + 1):
        sub = [[M[i][j] for j in range(k)] for i in range(k)]
        minors.append(det_q(sub))
    return minors


def assert_spd_q(M, label):
    n = len(M)
    for i in range(n):
        for j in range(n):
            assert M[i][j] == M[j][i], f"{label}: not symmetric at ({i},{j})"
    minors = leading_principal_minors_q(M)
    for k, val in enumerate(minors, start=1):
        assert val > 0, f"{label}: leading minor {k} is not positive: {val}"
    return minors


def rayleigh_q(M, w):
    n = len(w)
    num = sum(w[i] * M[i][j] * w[j] for i in range(n) for j in range(n))
    den = sum(w[i] * w[i] for i in range(n))
    assert den > 0
    return num / den


def trace_q(M):
    return sum(M[i][i] for i in range(len(M)))


def certify_family_I_and_II_symbolic():
    """Certify exact polynomial factorizations of Delta_I(theta) and Delta_II(theta)
    for E = diag(1, 4, 16), K = diag(1, theta, theta^2), theta = 2^{-p} in (0, 1/4)."""
    theta = sp.Symbol("theta", positive=True)
    Ev = [sp.Integer(1), sp.Integer(4), sp.Integer(16)]
    Kv = [sp.Integer(1), theta, theta**2]
    Em = sp.diag(*Ev)
    Km = sp.diag(*Kv)

    z = sp.Matrix([1, 1, 1])
    v = sp.Matrix([theta, -(1 + theta), 1])
    u = v.cross(z)

    assert sp.simplify(z.dot(v)) == 0
    assert sp.simplify((v.T * Km * z)[0]) == 0
    assert sp.simplify(u.dot(z)) == 0
    assert sp.simplify(u.dot(v)) == 0

    z2 = sp.Integer(3)
    v2 = sp.simplify(v.dot(v))
    lstar = sp.simplify((z.T * Km * z)[0] / z2)
    vKv = sp.simplify((v.T * Km * v)[0] / v2)
    gap = sp.factor(lstar - vKv)
    expected_gap = (theta - 1) ** 2 * (theta + 2) * (2 * theta + 1) / (
        6 * (theta**2 + theta + 1)
    )
    assert sp.simplify(gap - expected_gap) == 0

    # Family I: rank-2 PSD k = 2 (bottom eigenvalue) asymptotic determinant
    uEu = sp.simplify((u.T * Em * u)[0])
    uEv = sp.simplify((u.T * Em * v)[0])
    a = sp.simplify(uEu * v - uEv * u)
    hv2 = sp.simplify((a.T * Em * a)[0])
    M11 = sp.simplify((a.T * (Em * (Km - lstar * sp.eye(3))) * a)[0] + (lstar - vKv) * hv2)
    M22 = sp.simplify(sum(z[i] ** 2 * (Kv[i] - lstar) / Ev[i] for i in range(3)))
    M12 = sp.simplify((a.T * (Km - lstar * sp.eye(3)) * z)[0])
    Delta_I = sp.factor(M11 * M22 - M12**2)
    expected_Delta_I = (
        -sp.Rational(63, 2)
        * (theta - 1) ** 3
        * (theta + 2)
        * (2 * theta + 1)
        * (4 * theta - 1)
        * (theta**2 + theta + 1)
        * (theta**2 + 10 * theta + 4)
    )
    assert sp.simplify(Delta_I - expected_Delta_I) == 0
    assert Delta_I.subs(theta, sp.Rational(1, 4)) == 0

    # Family II: rank-2 PSD k = 1 (spectral norm) asymptotic determinant
    s = sp.sqrt(z2 * v2)
    C = sp.Matrix(
        [
            [(z.T * Em * z)[0] / z2, (z.T * Em * v)[0] / s],
            [(z.T * Em * v)[0] / s, (v.T * Em * v)[0] / v2],
        ]
    )
    tau = sp.simplify(C.trace())
    delta = sp.factor(C.det())
    expected_delta = 2 * (8 * theta**2 + 20 * theta + 23) / (theta**2 + theta + 1)
    assert sp.simplify(delta - expected_delta) == 0

    EK = sp.Matrix(
        [
            [(z.T * Em * Km * z)[0] / z2, (z.T * Em * Km * v)[0] / s],
            [(z.T * Em * Km * v)[0] / s, (v.T * Em * Km * v)[0] / v2],
        ]
    )
    DK = sp.diag(lstar, vKv)
    adjC = sp.Matrix([[C[1, 1], -C[0, 1]], [-C[1, 0], C[0, 0]]])
    adjDK = sp.diag(vKv, lstar)
    sqd = sp.Symbol("sqd", positive=True)
    T_num = sp.simplify(
        ((adjC + sqd * sp.eye(2)) * adjDK * (adjC + sqd * sp.eye(2)) * EK).trace()
    )
    num_poly = sp.Poly(
        sp.expand((EK.det() + delta * DK.det()) * (tau + 2 * sqd) - T_num), sqd
    )
    A_c = sp.Integer(0)
    B_c = sp.Integer(0)
    for (deg,), coeff in num_poly.terms():
        if deg % 2 == 0:
            A_c += coeff * (delta ** (deg // 2))
        else:
            B_c += coeff * (delta ** (deg // 2))
    assert sp.simplify(B_c) == 0, f"Unexpected square-root term: {B_c}"
    expected_A_c = (
        -(theta - 4)
        * (theta - 1) ** 4
        * (theta + 2) ** 2
        * (2 * theta + 1) ** 2
        * (4 * theta - 1)
        / (6 * (theta**2 + theta + 1) ** 3)
    )
    assert sp.simplify(A_c - expected_A_c) == 0
    assert A_c.subs(theta, sp.Rational(1, 4)) == 0
    print("[PASS] Symbolic factorizations of Delta_I(theta) and Delta_II(theta) certified.")


def certify_general_3pt_factorization():
    """Certify general 3-point reciprocal-concavity factor in Delta_I."""
    e1, e2, e3, k1, k2, k3 = sp.symbols("e1 e2 e3 k1 k2 k3", positive=True)
    Eg = [e1, e2, e3]
    Kg = [k1, k2, k3]
    zg = sp.Matrix([1, 1, 1])
    vg = sp.Matrix([k2 - k3, k3 - k1, k1 - k2])
    ug = vg.cross(zg)
    Emg = sp.diag(*Eg)
    Kmg = sp.diag(*Kg)
    v2g = sp.simplify(vg.dot(vg))
    lstarg = (k1 + k2 + k3) / 3
    vKvg = sp.simplify((vg.T * Kmg * vg)[0] / v2g)
    uEug = sp.simplify((ug.T * Emg * ug)[0])
    uEvg = sp.simplify((ug.T * Emg * vg)[0])
    ag = sp.simplify(uEug * vg - uEvg * ug)
    hv2g = sp.simplify((ag.T * Emg * ag)[0])
    M11g = sp.simplify(
        (ag.T * (Emg * (Kmg - lstarg * sp.eye(3))) * ag)[0] + (lstarg - vKvg) * hv2g
    )
    M22g = sp.simplify(sum((Kg[i] - lstarg) / Eg[i] for i in range(3)))
    M12g = sp.simplify((ag.T * (Kmg - lstarg * sp.eye(3)) * zg)[0])
    Dg = sp.factor(M11g * M22g - M12g**2)
    # Check exact divisibility by the reciprocal-concavity defect:
    recip_defect = (
        e1 * e2 * (k1 - k2) - e1 * e3 * (k1 - k3) + e2 * e3 * (k2 - k3)
    )
    quot = sp.simplify(Dg / recip_defect)
    assert sp.Poly(sp.expand(quot * e1 * e2 * e3), e1, e2, e3, k1, k2, k3) is not None
    # Verify exact vanishing on k_i = a / e_i + c:
    a_sym, c_sym = sp.symbols("a c")
    assert sp.simplify(
        Dg.subs({k1: a_sym / e1 + c_sym, k2: a_sym / e2 + c_sym, k3: a_sym / e3 + c_sym})
    ) == 0
    print("[PASS] General 3-point reciprocal-concavity factorization certified.")


def certify_p4_exact_witnesses():
    """Certify exact rational SPD 3x3 counterexamples at p = 4 (both k = 1 and k = 2)."""
    E = diag_q([Fraction(1), Fraction(4), Fraction(16)])
    sqE = diag_q([Fraction(1), Fraction(2), Fraction(4)])
    K = diag_q([Fraction(1), Fraction(1, 16), Fraction(1, 256)])

    # Witness 1 (k = 1, spectral norm violation: lambda_max(P) < 83/20 < lambda_max(Q))
    H_II = [
        [Fraction(3, 10), Fraction(3, 10), Fraction(2, 10)],
        [Fraction(3, 10), Fraction(9, 10), Fraction(-1, 10)],
        [Fraction(2, 10), Fraction(-1, 10), Fraction(4, 10)],
    ]
    assert_spd_q(H_II, "H_II (p=4, k=1)")
    P_II = mat_add_q(mat_mul_q(mat_mul_q(H_II, E), H_II), K)
    Q_II = mat_add_q(mat_mul_q(mat_mul_q(sqE, mat_mul_q(H_II, H_II)), sqE), K)
    assert trace_q(P_II) == trace_q(Q_II)
    tau = Fraction(83, 20)
    assert_spd_q(mat_sub_q(scale_id_q(3, tau), P_II), "tau*I - P_II")
    w_II = [Fraction(-2), Fraction(-17), Fraction(11)]
    rq_II = rayleigh_q(Q_II, w_II)
    assert rq_II > tau, f"Expected rq_II > tau, got {rq_II} vs {tau}"

    # Witness 2 (k = 2, Ky Fan sum violation: lambda_min(Q) < 27/100 < lambda_min(P))
    H_I = [
        [Fraction(27, 20), Fraction(-12, 20), Fraction(-14, 20)],
        [Fraction(-12, 20), Fraction(8, 20), Fraction(5, 20)],
        [Fraction(-14, 20), Fraction(5, 20), Fraction(10, 20)],
    ]
    assert_spd_q(H_I, "H_I (p=4, k=2)")
    P_I = mat_add_q(mat_mul_q(mat_mul_q(H_I, E), H_I), K)
    Q_I = mat_add_q(mat_mul_q(mat_mul_q(sqE, mat_mul_q(H_I, H_I)), sqE), K)
    assert trace_q(P_I) == trace_q(Q_I)
    sigma = Fraction(27, 100)
    assert_spd_q(mat_sub_q(P_I, scale_id_q(3, sigma)), "P_I - sigma*I")
    w_I = [Fraction(-2), Fraction(-19), Fraction(7)]
    rq_I = rayleigh_q(Q_I, w_I)
    assert rq_I < sigma, f"Expected rq_I < sigma, got {rq_I} vs {sigma}"
    print("[PASS] Exact rational SPD 3x3 witnesses at p = 4 (k = 1 and k = 2) certified.")


def certify_n3_lower_bound_and_n4_corner1():
    """Certify exact rational witnesses for n = 3 lower bound (K = -E^2)
    and n = 4 non-operator-monotone dual-convex Corner1."""
    # n = 3 lower bound: E = diag(1, 4, 16), K = -E^2 = diag(-1, -16, -256)
    E3 = diag_q([Fraction(1), Fraction(4), Fraction(16)])
    sqE3 = diag_q([Fraction(1), Fraction(2), Fraction(4)])
    K3 = diag_q([Fraction(-1), Fraction(-16), Fraction(-256)])
    H_tri = [
        [Fraction(0), Fraction(7), Fraction(0)],
        [Fraction(7), Fraction(0), Fraction(3)],
        [Fraction(0), Fraction(3), Fraction(0)],
    ]
    P3 = mat_add_q(mat_mul_q(mat_mul_q(H_tri, E3), H_tri), K3)
    Q3 = mat_add_q(mat_mul_q(mat_mul_q(sqE3, mat_mul_q(H_tri, H_tri)), sqE3), K3)
    assert trace_q(P3) == trace_q(Q3)
    tau3 = Fraction(215)
    assert_spd_q(mat_sub_q(scale_id_q(3, tau3), P3), "215*I - P3")
    e2_vec = [Fraction(0), Fraction(1), Fraction(0)]
    rq3 = rayleigh_q(Q3, e2_vec)
    assert rq3 == Fraction(216) and rq3 > tau3

    # n = 4 Corner1: E4 = diag(1, 16, 256, 4096), K4 = diag(270, 255, 15, 0)
    e4 = [Fraction(1), Fraction(16), Fraction(256), Fraction(4096)]
    k4 = [Fraction(270), Fraction(255), Fraction(15), Fraction(0)]
    # Verify all four 3-point dual-convexity inequalities:
    for i, j, m in [(0, 1, 2), (1, 2, 3), (0, 1, 3), (0, 2, 3)]:
        ratio = (k4[i] - k4[j]) / (k4[j] - k4[m])
        lo = (e4[j] - e4[i]) / (e4[m] - e4[j])
        hi = (Fraction(1) / e4[i] - Fraction(1) / e4[j]) / (
            Fraction(1) / e4[j] - Fraction(1) / e4[m]
        )
        assert lo <= ratio <= hi, f"3-point dual convexity failed on {(i, j, m)}"

    E4 = diag_q(e4)
    sqE4 = diag_q([Fraction(1), Fraction(4), Fraction(16), Fraction(64)])
    K4 = diag_q(k4)
    H4 = [
        [Fraction(-5, 20), Fraction(70, 20), Fraction(0), Fraction(0)],
        [Fraction(70, 20), Fraction(-13, 20), Fraction(-16, 20), Fraction(1, 20)],
        [Fraction(0), Fraction(-16, 20), Fraction(-1, 20), Fraction(-6, 20)],
        [Fraction(0), Fraction(1, 20), Fraction(-6, 20), Fraction(-2, 20)],
    ]
    P4 = mat_add_q(mat_mul_q(mat_mul_q(H4, E4), H4), K4)
    Q4 = mat_add_q(mat_mul_q(mat_mul_q(sqE4, mat_mul_q(H4, H4)), sqE4), K4)
    assert trace_q(P4) == trace_q(Q4)
    tau4 = Fraction(503)
    assert_spd_q(mat_sub_q(scale_id_q(4, tau4), P4), "503*I - P4")
    w4 = [Fraction(-1), Fraction(17), Fraction(2), Fraction(10)]
    rq4 = rayleigh_q(Q4, w4)
    assert rq4 > tau4, f"Expected rq4 > 503, got {rq4}"
    print("[PASS] Exact rational witnesses for n = 3 lower bound and n = 4 Corner1 certified.")


def certify_master_xy_yx_and_rank1_identities():
    """Certify symbolic matrix identities for Theorem 3 (XY/YX master theorem)
    and the rank-1 single-crossing secular identity."""
    # Symbolic 3x3 Hermitian H (real symmetric for simplicity, plus imaginary skew) and diagonal E
    a_s, b_s = sp.symbols("a b", real=True)
    e1, e2, e3 = sp.symbols("e1 e2 e3", positive=True)
    h11, h22, h33, h12r, h12i, h13r, h13i, h23r, h23i = sp.symbols(
        "h11 h22 h33 h12r h12i h13r h13i h23r h23i", real=True
    )
    I_u = sp.I
    H = sp.Matrix(
        [
            [h11, h12r + I_u * h12i, h13r + I_u * h13i],
            [h12r - I_u * h12i, h22, h23r + I_u * h23i],
            [h13r - I_u * h13i, h23r - I_u * h23i, h33],
        ]
    )
    sqE = sp.diag(e1, e2, e3)
    E = sqE * sqE
    Einv = sp.diag(1 / (e1**2), 1 / (e2**2), 1 / (e3**2))
    sqEinv = sp.diag(1 / e1, 1 / e2, 1 / e3)

    X = H * sqE + b_s * sqE + I_u * a_s * sqEinv
    Y = sqE * H - b_s * sqE - I_u * a_s * sqEinv
    K = a_s**2 * Einv - b_s**2 * E
    P = H * E * H + K
    Q = sqE * (H * H) * sqE + K

    XY_shift = sp.expand(X * Y + 2 * I_u * a_s * b_s * sp.eye(3))
    YX_shift = sp.expand(Y * X + 2 * I_u * a_s * b_s * sp.eye(3))
    WP = sp.simplify(XY_shift - P)
    WQ = sp.simplify(YX_shift - Q)

    # WP must be skew-Hermitian (WP + WP^* = 0), so Re(XY_shift) = P
    assert sp.simplify(WP + WP.H) == sp.zeros(3, 3)
    # WQ must be Hermitian (WQ = WQ^*) and odd in a_s, so YX_shift is Hermitian and
    # averaging a_s and -a_s recovers Q identically!
    assert sp.simplify(WQ - WQ.H) == sp.zeros(3, 3)
    assert sp.simplify(WQ + WQ.subs(a_s, -a_s)) == sp.zeros(3, 3)

    # Rank-1 secular identity: f_r(lam) = (1 + lam * f_q(lam)) / abar
    lam = sp.Symbol("lam")
    a1, a2, a3, q1, q2, q3 = sp.symbols("a1 a2 a3 q1 q2 q3", positive=True)
    # Normalize q1 + q2 + q3 = 1 by substituting q3 = 1 - q1 - q2
    q3_sub = 1 - q1 - q2
    abar = a1 * q1 + a2 * q2 + a3 * q3_sub
    fq = q1 / (a1 - lam) + q2 / (a2 - lam) + q3_sub / (a3 - lam)
    fr = (a1 * q1 / (a1 - lam) + a2 * q2 / (a2 - lam) + a3 * q3_sub / (a3 - lam)) / abar
    assert sp.simplify(fr - (1 + lam * fq) / abar) == 0
    print("[PASS] Symbolic XY/YX master theorem and rank-1 secular identities certified.")


def main():
    certify_family_I_and_II_symbolic()
    certify_general_3pt_factorization()
    certify_p4_exact_witnesses()
    certify_n3_lower_bound_and_n4_corner1()
    certify_master_xy_yx_and_rank1_identities()
    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()
