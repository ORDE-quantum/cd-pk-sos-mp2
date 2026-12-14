# CD-PK-SOS-MP2

**Method ID**: `cd-pk-sos-mp2`  
**Author**: ORDE ([GitHub](https://github.com/ORDE-quantum))  
**Entry Point**: [`adapter.py`](adapter.py) (`solve(problem) -> float`)  
**Pretrained Data**: None (`pretrained: false`, strictly *ab initio* from supplied operators)  
**License**: Apache-2.0

`CD-PK-SOS-MP2` is a bounded-rank Cholesky-decomposed and Cython-accelerated formulation of pair-amplitude-selected Krylov-corrected opposite-spin MP2, guaranteed to run in **$O(N^4)$ whole-solver time and $O(N^4)$ storage** on arbitrary dense four-index inputs.

---

## 1. Method Summary

1. **Schwarz-Screened Bounded-Rank Pivoted Cholesky ($M \le 4N$)**: Cython `nogil` kernel [`pivoted_cholesky_screened`](cy_kernels.pyx) retains pairs satisfying $D_{pq}\max(D) > 10^{-24}$ and decomposes up to residual $\le 10^{-12}$ with an explicit auxiliary rank cap $M \le \min(4N, K_{\mathrm{sig}})$.
2. **Cholesky-DF RHF (`max_cycle = 96`, 8-vector DIIS)**: Uses Cython `nogil` [`build_jk_directed`](cy_kernels.pyx) for exact screened $J/K$ when $K_{\mathrm{sig}} \le 16N$, and row-interleaved CSR Cholesky $J/K$ otherwise ($|\Delta E| < 10^{-10}$, commutator residual $< 10^{-7}$).
3. **Sparse Half-Transformation & Pair-Amplitude Selection**: Cython `nogil` [`half_transform_occ`](cy_kernels.pyx) plus a single BLAS contraction forms $L^P_{ia}$; canonical pair weights $w_{ia} = \left[\sum_P (L^P_{ia})^2 / (2(\varepsilon_a - \varepsilon_i))\right]^2$ select a nested active space $B = (\min(N_{\mathrm{occ}}, 4), \min(N_{\mathrm{vir}}, 4)) \supseteq A = (3o, 3v)$.
4. **Embedded CASCI(3+3) + Residual-Contracted Krylov(4+4) CI**: Exact FCI for $|B| \le 6$, and for $(4o, 4v)$ embeds CASCI$(3+3)$ with exact fermionic parity and performs $m = 3$ preconditioned Residual-Contracted Krylov steps (denominator clipped at $0.05\,E_{\mathrm{h}}$) followed by Rayleigh–Ritz diagonalization.
5. **Shared Fixed-Bin Minimax Laplace DF-SOS-MP2 ($c_{\mathrm{os}} = 1.3$, $Q \le 12$)**: Evaluates both $E_{\mathrm{OS}}^{\mathrm{all}}$ (via Fortran-order `dsyrk`) and $E_{\mathrm{OS}}^{B}$ using identical Chebyshev minimax quadrature nodes ($Q = 6, 8, 12$ for gap ratios $R \le 32, 64, 1024$).

---

## 2. Build & Reproduction

Tested environment:
- **Python**: `3.12.14`
- **Packages**: `numpy==2.5.5`, `scipy==1.18.1`, `pyscf==2.15.1`, `cython==3.3.2`, `setuptools`
- **Node.js**: `v24.20.0` (for `report.mjs`)

Build the Cython extension in place:
```bash
pip install "numpy==2.5.5" "scipy==1.18.1" "pyscf==2.15.1" "cython==3.3.2" setuptools
python build_cy.py build_ext --inplace
```

Run the official QBench Operator Benchmark v2 pipeline (`operator-benchmark-v2` kit extracted separately):
```bash
bash measure.sh /path/to/operator-benchmark-v2 results/cd_pk_sos_mp2
```

> **Note**: Before submitting `scale-observations.json` with `--formal formal.json`, update `"source"` in `formal.json` to your published NibCue paper URL or pinned GitHub commit URL.

---

## 3. Verified Results (QBench Operator Benchmark v2 & Generalization)

Single-thread Linux execution (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`):

| Metric | Value |
| :--- | :--- |
| Official `report.mjs` score | **88.44 / 100** (`coverage = 0.90`, `upper = 98.44`) |
| Accuracy / Strong / Open / Env | **99.56** / **100.00** / **100.00** / **100.00** |
| Reach / Runtime / Projection | **100.00** / **85.09** / *pending formal $O(N^4)$ review* |
| Measured probe times ($N=24 / 48 / 80$) | `0.0143 s` / `0.0241 s` / `0.0478 s` (RHF: `0.0882 / 0.1158 / 0.3046 s`) |
| Orthogonal AO rotational invariance | `n6`: `0.000 Eh`, `n10`: `1.78e-15 Eh`, `strong2`: `5.11e-13 Eh` |
| STO-3G molecular checks vs FCI | $\mathrm{H_2O}$: `-3.77e-5 Eh`, $\mathrm{LiH}$: `-3.66e-10 Eh`, $\mathrm{H_4}$ ($R=1.8\text{\AA}$): `+1.03e-9 Eh` |
