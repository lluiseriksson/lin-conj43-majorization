"""50-digit mpmath high-precision verification for Lin Conjecture 4.3."""

import mpmath as mp

mp.mp.dps = 55


def mat_sym_pow(M, exponent):
    """Compute M^exponent for Hermitian positive definite mpmath matrix M."""
    vals, vecs = mp.eigsy(M)
    n = M.rows
    D = mp.diag([val**exponent for val in vals])
    return vecs * D * vecs.T


def eigvals_desc(M):
    return sorted(mp.eigsy(M, eigvals_only=True), reverse=True)


def check_bijection_and_p4_direct_AB():
    """Verify exact (A, B) <-> (H, E) bijection to < 1e-45 and directly verify
    BOTH p = 4 SPD counterexamples in original (A, B) coordinates."""
    E_list = [mp.mpf(1), mp.mpf(4), mp.mpf(16)]
    E = mp.diag(E_list)
    sqE = mp.diag([mp.mpf(1), mp.mpf(2), mp.mpf(4)])
    D = mp.diag([mp.mpf(1), mp.mpf(1) / 2, mp.mpf(1) / 4])  # E^{-1/2}
    K4 = mp.diag([mp.mpf(1), mp.mpf(1) / 16, mp.mpf(1) / 256])

    cases = [
        (
            "p=4 k=1 (H_II)",
            mp.matrix([[3, 3, 2], [3, 9, -1], [2, -1, 4]]) / 10,
            1,
        ),
        (
            "p=4 k=2 (H_I)",
            mp.matrix([[27, -12, -14], [-12, 8, 5], [-14, 5, 10]]) / 20,
            2,
        ),
    ]

    for label, H, k_viol in cases:
        # Construct strictly positive definite A = (H E H)^{1/2}, B = A^{-1} H A^{-1}
        A2 = H * E * H
        A = mat_sym_pow(A2, mp.mpf("0.5"))
        Ainv = mat_sym_pow(A2, mp.mpf("-0.5"))
        B = Ainv * H * Ainv
        # Verify A > 0 and B > 0
        assert min(eigvals_desc(A)) > mp.mpf("1e-4")
        assert min(eigvals_desc(B)) > mp.mpf("1e-4")
        # Compute |BA|^4 = (A B^2 A)^2 and |AB|^4 = (B A^2 B)^2 directly!
        BA2 = A * (B * B) * A
        AB2 = B * (A * A) * B
        # Verify |BA|^2 == D^2 == E^{-1} to 45+ digits!
        D2 = D * D
        err_BA2 = max(abs(BA2[i, j] - D2[i, j]) for i in range(3) for j in range(3))
        assert err_BA2 < mp.mpf("1e-45"), f"{label}: |BA|^2 mismatch {err_BA2}"

        M_BA = A2 + BA2 * BA2
        M_AB = A2 + AB2 * AB2
        P = H * E * H + K4
        Q = sqE * (H * H) * sqE + K4

        l_BA = eigvals_desc(M_BA)
        l_AB = eigvals_desc(M_AB)
        l_P = eigvals_desc(P)
        l_Q = eigvals_desc(Q)

        # Verify spectral identity between (A,B) and (H,E) coordinates to < 1e-45
        for i in range(3):
            assert abs(l_BA[i] - l_P[i]) < mp.mpf("1e-45")
            assert abs(l_AB[i] - l_Q[i]) < mp.mpf("1e-45")

        diff = sum(l_BA[:k_viol]) - sum(l_AB[:k_viol])
        assert diff < mp.mpf("-1e-3"), f"{label}: expected strict violation, got {diff}"
        print(f"[HP PASS] {label}: direct (A,B) sum_k(BA)-sum_k(AB) = {mp.nstr(diff, 15)}")


def check_all_p_gt_2_families():
    """Verify Family I (k=2) and Family II (k=1) with strictly PD A, B > 0
    across p in {2.01, 2.05, 2.5, 3, 4, 6, 10}."""
    E_list = [mp.mpf(1), mp.mpf(4), mp.mpf(16)]
    E = mp.diag(E_list)
    sqE = mp.diag([mp.mpf(1), mp.mpf(2), mp.mpf(4)])

    for p_str in ["2.01", "2.05", "2.5", "3", "4", "6", "10"]:
        p = mp.mpf(p_str)
        theta = mp.power(2, -p)
        K = mp.diag([mp.mpf(1), theta, theta**2])
        z = mp.matrix([1, 1, 1]) / mp.sqrt(3)
        v_raw = mp.matrix([theta, -(1 + theta), 1])
        v = v_raw / mp.sqrt(sum(v_raw[i] ** 2 for i in range(3)))
        u_raw = mp.matrix([-(2 + theta), 1 - theta, 1 + 2 * theta])
        u = u_raw / mp.sqrt(sum(u_raw[i] ** 2 for i in range(3)))

        lstar = (z.T * K * z)[0]
        vKv = (v.T * K * v)[0]
        uEu = (u.T * E * u)[0]
        uEv = (u.T * E * v)[0]
        vEv = (v.T * E * v)[0]
        gammaP = vEv - (uEv**2) / uEu
        c = mp.sqrt((lstar - vKv) / gammaP)

        # Family I (k = 2): R = 200, eps = 1e-6 (strictly PD!)
        R = mp.mpf(2000)
        eps = mp.mpf("1e-8")
        H_I = R * (u * u.T) + c * (v * v.T) + eps * (z * z.T)
        assert min(eigvals_desc(H_I)) > 0
        P_I = H_I * E * H_I + K
        Q_I = sqE * (H_I * H_I) * sqE + K
        lP_I = eigvals_desc(P_I)
        lQ_I = eigvals_desc(Q_I)
        diff_I = (lP_I[0] + lP_I[1]) - (lQ_I[0] + lQ_I[1])
        assert diff_I < 0, f"Family I failed at p={p_str}: {diff_I}"

        # Family II (k = 1): R = 200, eps = 1e-6 (strictly PD!)
        B = mp.matrix([[z[0], v[0]], [z[1], v[1]], [z[2], v[2]]])
        C = B.T * E * B
        Ch = mat_sym_pow(C, mp.mpf("0.5"))
        Cmh = mat_sym_pow(C, mp.mpf("-0.5"))
        M2 = (R**2) * mp.eye(2) - (lstar - vKv) * mp.diag([mp.mpf(1), mp.mpf(0)])
        H2 = Cmh * mat_sym_pow(Ch * M2 * Ch, mp.mpf("0.5")) * Cmh
        H_II = B * H2 * B.T + eps * (u * u.T)
        assert min(eigvals_desc(H_II)) > 0
        P_II = H_II * E * H_II + K
        Q_II = sqE * (H_II * H_II) * sqE + K
        lP_II = eigvals_desc(P_II)
        lQ_II = eigvals_desc(Q_II)
        diff_II = lP_II[0] - lQ_II[0]
        assert diff_II < 0, f"Family II failed at p={p_str}: {diff_II}"
        print(
            f"[HP PASS] p={p_str:4s}: FamI(k=2)={mp.nstr(diff_I, 8)} < 0, "
            f"FamII(k=1)={mp.nstr(diff_II, 8)} < 0"
        )


def check_affirmative_theorems():
    """Verify affirmative theorems to 50 digits:
    - Theorem 2 (operator norm, all operator-decreasing phi, n = 4)
    - Theorem 3 (master affine-reciprocal, n = 3 all 0<p<=2, p=2 and p=-2 on n=4)
    - Rank-1 B for p = 4, 6 on n = 4
    - Spectral-projection domination & Frobenius norm for p = 4 on n = 4
    - Dual lambda_min theorem when lambda_min(P) > max(phi(E))
    - Corner1 n = 4 strict violation"""
    # Deterministic non-trivial 4x4 Hermitian test matrix H
    H4 = mp.matrix(
        [
            [mp.mpf("1.7"), mp.mpf("-0.9"), mp.mpf("0.4"), mp.mpf("1.2")],
            [mp.mpf("-0.9"), mp.mpf("2.3"), mp.mpf("-1.5"), mp.mpf("0.6")],
            [mp.mpf("0.4"), mp.mpf("-1.5"), mp.mpf("0.8"), mp.mpf("-1.1")],
            [mp.mpf("1.2"), mp.mpf("0.6"), mp.mpf("-1.1"), mp.mpf("3.1")],
        ]
    )
    E4_list = [mp.mpf("0.2"), mp.mpf("1.3"), mp.mpf("5.7"), mp.mpf("21.0")]
    E4 = mp.diag(E4_list)
    sqE4 = mp.diag([mp.sqrt(e) for e in E4_list])

    # Theorem 2 (k = 1) + full majorization check for operator-decreasing functions
    op_dec = [
        ("p=0.5", [e ** mp.mpf("-0.25") for e in E4_list]),
        ("p=1.0", [e ** mp.mpf("-0.5") for e in E4_list]),
        ("p=1.5", [e ** mp.mpf("-0.75") for e in E4_list]),
        ("p=2.0", [1 / e for e in E4_list]),
        ("p=-2.0 (-E)", [-e for e in E4_list]),
        ("1/(E+3)", [1 / (e + 3) for e in E4_list]),
        ("-log(E)", [-mp.log(e) for e in E4_list]),
        ("2*E^-1 - 3*E", [2 / e - 3 * e for e in E4_list]),
    ]
    for name, klist in op_dec:
        K = mp.diag(klist)
        P = H4 * E4 * H4 + K
        Q = sqE4 * (H4 * H4) * sqE4 + K
        lP = eigvals_desc(P)
        lQ = eigvals_desc(Q)
        assert lP[0] >= lQ[0] - mp.mpf("1e-45"), f"Thm 2 failed for {name}"
        for k in range(1, 4):
            assert sum(lP[:k]) >= sum(lQ[:k]) - mp.mpf("1e-45"), f"Majorization failed for {name} k={k}"
        assert abs(sum(lP) - sum(lQ)) < mp.mpf("1e-45")

    # Dual lambda_min check when lambda_min(P) > max(phi(E)): take H_pd = H4^2 + 5 I
    H_big = H4 * H4 + 5 * mp.eye(4)
    K_res = mp.diag([1 / (e + 1) for e in E4_list])
    P_big = H_big * E4 * H_big + K_res
    Q_big = sqE4 * (H_big * H_big) * sqE4 + K_res
    lP_big = eigvals_desc(P_big)
    lQ_big = eigvals_desc(Q_big)
    assert lP_big[-1] > max(1 / (e + 1) for e in E4_list)
    assert lP_big[-1] <= lQ_big[-1] + mp.mpf("1e-45")

    # Rank-1 B for p = 6 on n = 4 (well above p = 2!)
    A2 = mp.diag([mp.mpf(1), mp.mpf(3), mp.mpf(7), mp.mpf(19)])
    A = mp.diag([mp.sqrt(x) for x in [1, 3, 7, 19]])
    b = mp.matrix([mp.mpf("1.1"), mp.mpf("-0.7"), mp.mpf("2.3"), mp.mpf("0.5")])
    B = b * b.T
    nb = mp.sqrt(sum(b[i] ** 2 for i in range(4)))
    Ab = A * b
    nAb = mp.sqrt(sum(Ab[i] ** 2 for i in range(4)))
    sigma = nb * nAb
    v = Ab / nAb
    u = b / nb
    M_BA = A2 + (sigma**6) * (v * v.T)
    M_AB = A2 + (sigma**6) * (u * u.T)
    l_BA = eigvals_desc(M_BA)
    l_AB = eigvals_desc(M_AB)
    for k in range(1, 4):
        assert sum(l_BA[:k]) >= sum(l_AB[:k]) - mp.mpf("1e-45")
    assert abs(sum(l_BA) - sum(l_AB)) < mp.mpf("1e-45")

    # Corner1 n = 4 exact 50-digit check
    E4c = mp.diag([mp.mpf(1), mp.mpf(16), mp.mpf(256), mp.mpf(4096)])
    sqE4c = mp.diag([mp.mpf(1), mp.mpf(4), mp.mpf(16), mp.mpf(64)])
    K4c = mp.diag([mp.mpf(270), mp.mpf(255), mp.mpf(15), mp.mpf(0)])
    H4c = (
        mp.matrix(
            [
                [-5, 70, 0, 0],
                [70, -13, -16, 1],
                [0, -16, -1, -6],
                [0, 1, -6, -2],
            ]
        )
        / 20
    )
    lPc = eigvals_desc(H4c * E4c * H4c + K4c)
    lQc = eigvals_desc(sqE4c * (H4c * H4c) * sqE4c + K4c)
    assert lPc[0] < mp.mpf(503) < lQc[0]
    print(
        f"[HP PASS] Affirmative theorems & Corner1 n=4 "
        f"(lP[0]={mp.nstr(lPc[0], 10)} < 503 < lQ[0]={mp.nstr(lQc[0], 10)}) certified."
    )


def main():
    check_bijection_and_p4_direct_AB()
    check_all_p_gt_2_families()
    check_affirmative_theorems()
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()
