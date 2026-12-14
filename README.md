# Disproof of Lin's Eigenvalue Majorization Conjecture for Exponents Above Two and Exact Resolution of the Spectral-Norm, Low-Dimensional, and Low-Rank Cases

Author: Lluis Eriksson

Companion repository for the paper resolving Minghua Lin's Conjecture 4.3 (Commun. Contemp. Math. 19(5), 2017, 1650044; arXiv:1604.04141):

$$\lambda(A^2 + |BA|^p) \succ \lambda(A^2 + |AB|^p), \qquad A, B \ge 0,\; p > 0.$$

## Main Results

1. **Global refutation for all $p > 2$ and all $n \ge 3$ (Theorem 3.1, Proposition 3.2):** Two closed-form positive definite families (Family I for Ky Fan $(n-1)$-sum / bottom eigenvalue, Family II for spectral norm / top eigenvalue) disprove Lin's Conjecture 4.3 for every real $p > 2$ and every $n \ge 3$. Explicit rational $3 \times 3$ positive definite certificates at $p = 4$ also correct a published misquotation of Lin and Wolkowicz (2012, Corollary 2.3) for all even integers $p = 2k \ge 4$.
2. **Complete all-$(n, p)$ spectral-norm characterization (Theorem 4.2, Corollary 4.3, Proposition 4.5):** Via Hansen's inequality and a Pick-function inversion lemma, $\|A^2 + f(|BA|^2)\|_\infty \ge \|A^2 + f(|AB|^2)\|_\infty$ holds for all $n \ge 1$ and all operator monotone $f$ (in particular all $0 < p \le 2$), and fails for every $p > 2$ and $n \ge 3$. An explicit $4 \times 4$ rational witness shows scalar dual-convexity is strictly insufficient in dimension $n = 4$.
3. **Master $XY/YX$ theorem and exact $n = 3$ characterization (Theorems 5.1, 5.3):** Full majorization holds for all $n \ge 1$ for $H E H + a^2 E^{-1} - b^2 E + c I$ (resolving $p = 2$ and $p = -2$ globally) and characterizes $n = 3$ completely (Conjecture 4.3 holds for $n = 3$ if and only if $0 < p \le 2$).
4. **Low-dimensional, low-rank, and Frobenius resolution (Theorems 5.4, 5.5):** Full majorization holds for all $p > 0$ when $n \le 2$ or $\operatorname{rank}(B) \le 1$, together with universal spectral-projection domination and $\|A^2 + |BA|^p\|_2 \ge \|A^2 + |AB|^p\|_2$ for all $n \ge 1$ and $p > 0$.

## Verification Layers

- `verify/verify_zero_float.py`: Exact rational (`fractions.Fraction`) and symbolic (`sympy`) verification with AST counts `(0, 0, 0)`.
- `verify/hp_check.py`: 50-digit `mpmath` verification (`HP_ALL_PASS`) including direct $(A, B) > 0$ reconstruction.
- `tests/test_lin_conj43.py`: `pytest -W error` test suite with AST guard and adversarial negative controls.
- `lean/LinConj43.lean`: Lean 4.36.0 `Init`-only formalization (`-DwarningAsError=true`, zero `sorry`/`admit`/`native_decide`, axioms within `{propext, Quot.sound}`).
- `paper/main.tex` and `paper/main.pdf`: Clean LaTeX manuscript (zero warnings, zero overfull/underfull boxes).

## Reproduction

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
pytest -W error -v
lean -DwarningAsError=true lean/LinConj43.lean
```
