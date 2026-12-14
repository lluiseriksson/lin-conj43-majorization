"""Pytest verification suite (with AST zero-float guard and adversarial negative controls)
for Lin Conjecture 4.3."""

import ast
from fractions import Fraction
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "verify"))
import verify_zero_float as vzf  # noqa: E402


def test_zero_float_ast_guard():
    """Verify verify/verify_zero_float.py has AST counts (0, 0, 0):
    0 float literals, 0 float() calls, 0 forbidden float/numeric imports."""
    src = (REPO_ROOT / "verify" / "verify_zero_float.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    float_lits = 0
    float_calls = 0
    forbidden_imports = 0
    banned = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal", "statistics"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "evalf":
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned:
                    forbidden_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in banned:
                forbidden_imports += 1
    assert (float_lits, float_calls, forbidden_imports) == (0, 0, 0)


def test_verify_zero_float_script():
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "verify" / "verify_zero_float.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_FLOAT_ALL_PASS" in res.stdout


def test_hp_check_script():
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "verify" / "hp_check.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HP_ALL_PASS" in res.stdout


def test_negative_control_sylvester_threshold_sensitivity():
    """Adversarial negative control: moving the rational threshold tau below
    lambda_max(P_II) MUST fail the exact Sylvester SPD certificate."""
    E = vzf.diag_q([Fraction(1), Fraction(4), Fraction(16)])
    K = vzf.diag_q([Fraction(1), Fraction(1, 16), Fraction(1, 256)])
    H_II = [
        [Fraction(3, 10), Fraction(3, 10), Fraction(2, 10)],
        [Fraction(3, 10), Fraction(9, 10), Fraction(-1, 10)],
        [Fraction(2, 10), Fraction(-1, 10), Fraction(4, 10)],
    ]
    P_II = vzf.mat_add_q(vzf.mat_mul_q(vzf.mat_mul_q(H_II, E), H_II), K)
    # Valid threshold 83/20 = 4.15 passes:
    vzf.assert_spd_q(vzf.mat_sub_q(vzf.scale_id_q(3, Fraction(83, 20)), P_II), "valid")
    # Adversarial threshold 41/10 = 4.10 < 4.1473 MUST fail:
    with pytest.raises(AssertionError):
        vzf.assert_spd_q(vzf.mat_sub_q(vzf.scale_id_q(3, Fraction(41, 10)), P_II), "bad")


def test_negative_control_p2_boundary_no_violation():
    """Adversarial negative control: at p = 2 (theta = 1/4), both H_I and H_II
    MUST satisfy full majorization (no violation)."""
    E = np.diag([1.0, 4.0, 16.0])
    sqE = np.diag([1.0, 2.0, 4.0])
    K2 = np.diag([1.0, 0.25, 0.0625])
    for H in [
        np.array([[3, 3, 2], [3, 9, -1], [2, -1, 4]], dtype=float) / 10.0,
        np.array([[27, -12, -14], [-12, 8, 5], [-14, 5, 10]], dtype=float) / 20.0,
    ]:
        lP = np.sort(np.linalg.eigvalsh(H @ E @ H + K2))[::-1]
        lQ = np.sort(np.linalg.eigvalsh(sqE @ (H @ H) @ sqE + K2))[::-1]
        assert lP[0] >= lQ[0] - 1e-12
        assert lP[0] + lP[1] >= lQ[0] + lQ[1] - 1e-12
        assert abs(np.sum(lP) - np.sum(lQ)) < 1e-12


def test_negative_control_loewner_obstruction_corner1():
    """Adversarial negative control: verify that -Corner1 fails 4x4 Loewner
    positivity on {1, 16, 256, 4096}, whereas g(e) = -1/(e + 16) is Loewner PSD."""
    e = np.array([1.0, 16.0, 256.0, 4096.0])
    # Exact divided-difference Loewner matrix for g(e) = -1/(e + 16):
    g_op = -1.0 / (e + 16.0)
    gp_op = 1.0 / (e + 16.0) ** 2
    L_op = np.array(
        [
            [gp_op[i] if i == j else (g_op[i] - g_op[j]) / (e[i] - e[j]) for j in range(4)]
            for i in range(4)
        ]
    )
    assert np.min(np.linalg.eigvalsh(L_op)) >= -1e-15
    # Strictly operator monotone g(e) = -e^{-1/2} has strictly positive definite Loewner matrix:
    g_pow = -(e ** (-0.5))
    gp_pow = 0.5 * (e ** (-1.5))
    L_pow = np.array(
        [
            [gp_pow[i] if i == j else (g_pow[i] - g_pow[j]) / (e[i] - e[j]) for j in range(4)]
            for i in range(4)
        ]
    )
    assert np.min(np.linalg.eigvalsh(L_pow)) > 0.0

    # Any C^1 interpolant of Corner1 on [1,16,256,4096] with slopes <= linear/reciprocal bounds:
    # Check that Pick interpolation matrix M_{ij} = (g_i - g_j)/(e_i - e_j) on off-diagonals
    # with minimal compatible slopes [1, 1, 1/16, 1/256] is strictly indefinite!
    g_c = -np.array([270.0, 255.0, 15.0, 0.0])
    gp_c = np.array([1.0, 1.0, 15.0 / 240.0, 15.0 / 3840.0])
    L_c = np.array(
        [
            [gp_c[i] if i == j else (g_c[i] - g_c[j]) / (e[i] - e[j]) for j in range(4)]
            for i in range(4)
        ]
    )
    assert np.min(np.linalg.eigvalsh(L_c)) < -1e-3


def test_negative_control_hermiticity_required_for_p2():
    """Adversarial negative control: replacing Hermitian H with non-Hermitian H
    can violate lambda(H^* E H + E^{-1}) >- lambda(E^{1/2} H H^* E^{1/2} + E^{-1})."""
    E = np.diag([1.0, 4.0])
    sqE = np.diag([1.0, 2.0])
    Einv = np.diag([1.0, 0.25])
    H_non_herm = np.array([[0.0, 1.0], [0.0, 0.0]])
    # Here H^* E H = diag(0, 1), E^{1/2} H H^* E^{1/2} = diag(1, 0)
    # P = diag(1, 1.25), Q = diag(2, 0.25) -> lP = [1.25, 1.0], lQ = [2.0, 0.25] -> lQ[0] > lP[0]!
    lP = np.sort(np.linalg.eigvalsh(H_non_herm.T @ E @ H_non_herm + Einv))[::-1]
    lQ = np.sort(np.linalg.eigvalsh(sqE @ (H_non_herm @ H_non_herm.T) @ sqE + Einv))[::-1]
    assert lQ[0] > lP[0] + 0.5
