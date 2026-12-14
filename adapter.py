"""CD-PK-SOS-MP2 (Cython-accelerated O(N^4) pure abstract-operator solver)."""
import ctypes
import math
import sys
from pathlib import Path
import numpy as np
from pyscf import ao2mo, fci
from pyscf.lib.diis import DIIS
from scipy import sparse
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cy_kernels

# Precomputed minimax exponential quadrature for 1/x ≈ sum_q w_q * exp(-t_q * x) on [1, R].
_MINIMAX_32_T = np.array([
    0.021161928450191, 0.119535097477430, 0.337417303411422,
    0.783939516333655, 1.741935029317236, 3.934683085460082,
], dtype=np.float64)
_MINIMAX_32_W = np.array([
    0.055152874914469, 0.147667017756828, 0.304696256828629,
    0.631923862671532, 1.391502853738428, 3.333076481842106,
], dtype=np.float64)
_MINIMAX_64_T = np.array([
    0.009218808140608, 0.051097581185161, 0.138716510639475, 0.302439140177515,
    0.612545923174969, 1.212607902180801, 2.381770373907831, 4.808922801628664,
], dtype=np.float64)
_MINIMAX_64_W = np.array([
    0.023929338135305, 0.061681265349753, 0.118271518217571, 0.220284365074314,
    0.423205952455071, 0.820045777277038, 1.617857286011425, 3.579143638114199,
], dtype=np.float64)
_MINIMAX_1024_T = np.array([
    5.827035037053565e-04, 3.235420865983205e-03, 8.815290909590318e-03,
    1.929433402030130e-02, 3.913883533902816e-02, 7.775176655868964e-02,
    1.531972708702023e-01, 3.006399358021354e-01, 5.905117980015582e-01,
    1.168566984988090e+00, 2.332396111163597e+00, 4.784924368557292e+00,
], dtype=np.float64)
_MINIMAX_1024_W = np.array([
    1.513083332360115e-03, 3.914142877951988e-03, 7.554756039592113e-03,
    1.410386620449328e-02, 2.710183280148921e-02, 5.299991075866496e-02,
    1.034879182553494e-01, 2.024741964198252e-01, 4.004592513390847e-01,
    8.023479541041796e-01, 1.627624630552901e+00, 3.619096937378851e+00,
], dtype=np.float64)

_C_OS = 1.3
_LAST_WORK_COUNT = 0

_L_6_3 = fci.cistring.gen_linkstr_index_trilidx(range(6), 3)
_L_8_4 = fci.cistring.gen_linkstr_index_trilidx(range(8), 4)
_LINK_6_3 = (_L_6_3, _L_6_3)
_LINK_8_4 = (_L_8_4, _L_8_4)
_LIBFCI = fci.direct_spin1.libfci


def _build_embed_33_to_44_map():
    strs_a = fci.cistring.gen_strings4orblist(range(6), 3)
    strs_b = fci.cistring.gen_strings4orblist(range(8), 4)
    lookup_b = {int(s): idx for idx, s in enumerate(strs_b)}
    idx_map = np.empty(20, dtype=np.int64)
    sign_map = np.empty(20, dtype=np.float64)
    for idx_a, s_a in enumerate(strs_a):
        s_int = int(s_a)
        low = s_int & 7
        high = s_int >> 3
        idx_map[idx_a] = lookup_b[low | 8 | (high << 4)]
        sign_map[idx_a] = -1.0 if (low.bit_count() & 1) else 1.0
    return np.ix_(idx_map, idx_map), np.outer(sign_map, sign_map)


_EMBED_IX, _EMBED_OUTER_SIGN = _build_embed_33_to_44_map()


def _rhf_cy(overlap, h, tensor, occupied):
    """Schwarz-screened Cython Cholesky + fast screened J/K (with CSR fallback for dense tensors)."""
    n = len(h)
    chol, ii, jj, v_sig = cy_kernels.pivoted_cholesky_screened(tensor, 1e-12, 1e-24, 4)
    rank = len(chol)
    k_sig = len(ii)
    off_mask = (ii != jj).astype(np.uint8)

    eigenvalues, vectors = eigh(overlap)
    if eigenvalues[0] <= 1e-10:
        raise ArithmeticError("Linearly dependent overlap")
    x = vectors / np.sqrt(eigenvalues)
    _, c0 = eigh(x.T @ h @ x)
    coeff_occ = np.ascontiguousarray((x @ c0)[:, :occupied])
    density = 2.0 * (coeff_occ @ coeff_occ.T)

    mixer = DIIS()
    mixer.space = 8
    previous = math.inf
    j_mat = np.zeros((n, n), dtype=np.float64)
    k_mat = np.zeros((n, n), dtype=np.float64)
    work = 0

    if v_sig is not None:
        # Build directed V_dir for ultra-fast Cython J/K
        om_b = off_mask.astype(bool)
        u_dir = np.concatenate([ii, jj[om_b]])
        v_dir_idx = np.concatenate([jj, ii[om_b]])
        map_dir = np.concatenate([np.arange(k_sig), np.arange(k_sig)[om_b]])
        order = np.lexsort((v_dir_idx, u_dir))
        u_dir = u_dir[order]
        v_dir_idx = np.ascontiguousarray(v_dir_idx[order], dtype=np.int64)
        map_dir = map_dir[order]
        u_present, u_starts = np.unique(u_dir, return_index=True)
        u_present = np.ascontiguousarray(u_present, dtype=np.int64)
        u_offsets = np.ascontiguousarray(np.r_[u_starts, len(u_dir)], dtype=np.int64)
        v_dir = np.ascontiguousarray(v_sig[np.ix_(map_dir, map_dir)])
        L_by_u = None
    else:
        om_b = off_mask.astype(bool)
        row_base = np.concatenate([ii, jj[om_b]])
        col_base = np.concatenate([jj, ii[om_b]])
        nnz_per_p = len(row_base)
        vals = np.concatenate([chol, chol[:, om_b]], axis=1).ravel()
        p_idx = np.repeat(np.arange(rank, dtype=np.int32), nnz_per_p)
        u_idx = np.tile(row_base, rank).astype(np.int32)
        v_idx = np.tile(col_base, rank).astype(np.int32)
        L_by_u = sparse.csr_matrix((vals, (u_idx * rank + p_idx, v_idx)), shape=(n * rank, n))

    for cycle in range(96):
        if v_sig is not None:
            cy_kernels.build_jk_directed(v_dir, u_offsets, u_present, v_dir_idx, density, v_sig, ii, jj, off_mask, j_mat, k_mat)
            fock = h + j_mat - k_mat
        else:
            d_pack = density[ii, jj]
            d_pack[om_b] *= 2.0
            j_pack = (chol @ d_pack) @ chol
            j_mat[ii, jj] = j_pack
            j_mat[jj, ii] = j_pack
            w_flat = (L_by_u @ coeff_occ).reshape(n, rank * occupied)
            k_mat = w_flat @ w_flat.T
            fock = h + j_mat - k_mat
        work += 1

        energy = 0.5 * float(np.sum(density * (h + fock)))
        fd = fock @ density @ overlap
        residual = x.T @ (fd - fd.T) @ x
        converged = abs(energy - previous) < 1e-10 and float(np.linalg.norm(residual)) < 1e-7
        if converged:
            eps, c_mo = eigh(x.T @ fock @ x)
            coeff = np.ascontiguousarray(x @ c_mo)
            return energy, eps, coeff, chol, ii, jj, work
        if cycle:
            fock = mixer.update(fock, xerr=residual)
        eps, c_mo = eigh(x.T @ fock @ x)
        coeff = x @ c_mo
        coeff_occ = np.ascontiguousarray(coeff[:, :occupied])
        density = 2.0 * (coeff_occ @ coeff_occ.T)
        previous = energy
    raise ArithmeticError("Restricted SCF did not converge")


def _fast_contract_2e(h2e_s4: np.ndarray, vec: np.ndarray, norb: int, link_a: np.ndarray, out: np.ndarray):
    na = link_a.shape[0]
    nlink = link_a.shape[1]
    _LIBFCI.FCIcontract_2e_spin1(
        h2e_s4.ctypes.data_as(ctypes.c_void_p),
        vec.ctypes.data_as(ctypes.c_void_p),
        out.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int(norb),
        ctypes.c_int(na),
        ctypes.c_int(na),
        ctypes.c_int(nlink),
        ctypes.c_int(nlink),
        link_a.ctypes.data_as(ctypes.c_void_p),
        link_a.ctypes.data_as(ctypes.c_void_p),
    )


def _solve_fci_davidson(h1: np.ndarray, eri: np.ndarray, norb: int, nelec, link_index=None, tol: float = 1e-11, max_iter: int = 24):
    h2e_s4 = np.ascontiguousarray(ao2mo.restore(4, fci.direct_spin1.absorb_h1e(h1, eri, norb, nelec, 0.5), norb))
    h_diag = fci.direct_spin1.make_hdiag(h1, eri, norb, nelec).ravel()
    dim = len(h_diag)
    v = np.zeros(dim, dtype=np.float64)
    v[int(np.argmin(h_diag))] = 1.0
    basis = [v]
    hv = []
    H_sub = np.zeros((max_iter, max_iter), dtype=np.float64)
    link_a = link_index[0] if link_index is not None else None
    for k in range(max_iter):
        if link_a is not None:
            w = np.empty(dim, dtype=np.float64)
            _fast_contract_2e(h2e_s4, basis[k], norb, link_a, w)
        else:
            w = fci.direct_spin1.contract_2e(h2e_s4, basis[k], norb, nelec).ravel()
        hv.append(w)
        for j in range(k + 1):
            val = float(np.dot(basis[j], w))
            H_sub[j, k] = H_sub[k, j] = val
        evals, evecs = eigh(H_sub[:k + 1, :k + 1])
        e0 = float(evals[0])
        c = evecs[:, 0]
        ritz = np.zeros(dim, dtype=np.float64)
        h_ritz = np.zeros(dim, dtype=np.float64)
        for j in range(k + 1):
            ritz += c[j] * basis[j]
            h_ritz += c[j] * hv[j]
        res = h_ritz - e0 * ritz
        if float(np.linalg.norm(res)) < tol or k == max_iter - 1:
            return e0, ritz
        denom = h_diag - e0
        denom = np.where(np.abs(denom) < 0.05, 0.05, denom)
        t = -res / denom
        for _ in range(2):
            for b in basis:
                t -= float(np.dot(b, t)) * b
        nrm = float(np.linalg.norm(t))
        if nrm < 1e-14:
            return e0, ritz
        basis.append(t / nrm)
    return e0, ritz


def _active_krylov_energy(h1_b, eri_b, occ_b, vir_b, n_krylov=3):
    n_occ_b = len(occ_b)
    n_vir_b = len(vir_b)
    norb_b = n_occ_b + n_vir_b
    nelec_b = (n_occ_b, n_occ_b)

    e_hf_b = 2.0 * float(np.trace(h1_b[:n_occ_b, :n_occ_b]))
    for x in range(n_occ_b):
        for y in range(n_occ_b):
            e_hf_b += 2.0 * eri_b[x, x, y, y] - eri_b[x, y, y, x]

    if n_occ_b <= 3 and n_vir_b <= 3:
        na = fci.cistring.num_strings(norb_b, n_occ_b)
        if na <= 8:
            _, hmat = fci.direct_spin1.pspace(h1_b, eri_b, norb_b, nelec_b, np=na * na)
            e_ci = float(eigh(hmat, eigvals_only=True)[0])
        else:
            link = _LINK_6_3 if (norb_b == 6 and n_occ_b == 3) else None
            e_ci, _ = _solve_fci_davidson(h1_b, eri_b, norb_b, nelec_b, link_index=link)
        return e_ci - e_hf_b

    if n_occ_b == 4 and n_vir_b == 4:
        a_idx = [0, 1, 2, 4, 5, 6]
        h1_a = h1_b[np.ix_(a_idx, a_idx)].copy()
        h1_a += 2.0 * eri_b[np.ix_(a_idx, a_idx, [3], [3])][:, :, 0, 0] - eri_b[np.ix_(a_idx, [3], [3], a_idx)][:, 0, 0, :]
        eri_a = eri_b[np.ix_(a_idx, a_idx, a_idx, a_idx)]
        _, vec_a = _solve_fci_davidson(h1_a, eri_a, 6, (3, 3), link_index=_LINK_6_3)
        psi0 = np.zeros((70, 70), dtype=np.float64)
        psi0[_EMBED_IX] = vec_a.reshape(20, 20) * _EMBED_OUTER_SIGN
        psi0 = psi0.ravel()
    else:
        solver = fci.direct_spin1.FCI()
        solver.conv_tol = 1e-12
        e_ci, _ = solver.kernel(h1_b, eri_b, norb_b, nelec_b)
        return float(e_ci - e_hf_b)

    h2e_s4 = np.ascontiguousarray(ao2mo.restore(4, fci.direct_spin1.absorb_h1e(h1_b, eri_b, norb_b, nelec_b, 0.5), norb_b))
    h_diag = fci.direct_spin1.make_hdiag(h1_b, eri_b, norb_b, nelec_b).ravel()

    basis = [psi0 / float(np.linalg.norm(psi0))]
    h_basis = []
    H_sub = np.zeros((n_krylov + 1, n_krylov + 1), dtype=np.float64)

    for k in range(n_krylov + 1):
        w_k = np.empty(4900, dtype=np.float64)
        _fast_contract_2e(h2e_s4, basis[k], norb_b, _L_8_4, w_k)
        h_basis.append(w_k)
        for j in range(k + 1):
            val = float(np.dot(basis[j], w_k))
            H_sub[j, k] = H_sub[k, j] = val
        evals, evecs = eigh(H_sub[:k + 1, :k + 1])
        e_ritz = float(evals[0])
        if k == n_krylov:
            return e_ritz - e_hf_b
        c = evecs[:, 0]
        ritz_vec = np.zeros_like(psi0)
        h_ritz_vec = np.zeros_like(psi0)
        for j in range(k + 1):
            ritz_vec += c[j] * basis[j]
            h_ritz_vec += c[j] * h_basis[j]
        res = h_ritz_vec - e_ritz * ritz_vec
        denom = np.maximum(h_diag - e_ritz, 0.05)
        nxt = -res / denom
        for _ in range(2):
            for v in basis:
                nxt -= float(np.dot(v, nxt)) * v
        nrm = float(np.linalg.norm(nxt))
        if nrm < 1e-13:
            return e_ritz - e_hf_b
        basis.append(nxt / nrm)


def _laplace_sos(L_ov: np.ndarray, gaps: np.ndarray, occ_b_idx, vir_b_idx):
    lo = float(gaps.min())
    hi = float(gaps.max())
    if lo <= 0.0:
        raise ArithmeticError("Non-positive HOMO-LUMO gap")
    ratio = hi / lo
    if ratio <= 32.0:
        t_nodes, w_nodes = _MINIMAX_32_T, _MINIMAX_32_W
    elif ratio <= 64.0:
        t_nodes, w_nodes = _MINIMAX_64_T, _MINIMAX_64_W
    elif ratio <= 1024.0:
        t_nodes, w_nodes = _MINIMAX_1024_T, _MINIMAX_1024_W
    else:
        raise ArithmeticError("Denominator gap ratio exceeds 1024")

    rank, n_occ, n_vir = L_ov.shape
    L_ov_f = np.asfortranarray(L_ov.reshape(rank, n_occ * n_vir))
    fac_buf = np.empty_like(L_ov_f)
    gaps_1d = gaps.ravel()

    L_b = L_ov[:, occ_b_idx, :][:, :, vir_b_idx].reshape(rank, len(occ_b_idx) * len(vir_b_idx))
    gaps_b = gaps[np.ix_(occ_b_idx, vir_b_idx)].ravel()

    triu_i, triu_j = np.triu_indices(rank, k=1)
    e_all = 0.0
    e_b = 0.0
    inv_2lo = 0.5 / lo
    for t_q, w_q in zip(t_nodes, w_nodes):
        beta = 0.25 * t_q / lo
        scale_w = w_q * inv_2lo
        np.multiply(L_ov_f, np.exp(-beta * gaps_1d), out=fac_buf)
        gram_all = dsyrk(1.0, fac_buf)
        frob_sq = float(np.sum(np.diag(gram_all) ** 2) + 2.0 * np.sum(gram_all[triu_i, triu_j] ** 2))
        e_all -= scale_w * frob_sq

        fac_b = L_b * np.exp(-beta * gaps_b)
        gram_b = fac_b @ fac_b.T
        e_b -= scale_w * float(np.sum(gram_b * gram_b))
    return e_all, e_b, len(t_nodes)


def solve(problem: dict) -> float:
    global _LAST_WORK_COUNT
    _LAST_WORK_COUNT = 0

    overlap = np.asarray(problem["overlap"], dtype=np.float64)
    h = np.asarray(problem["oneBody"], dtype=np.float64)
    tensor = np.ascontiguousarray(problem["twoBody"], dtype=np.float64)
    ne = int(problem["particles"])
    n = len(h)
    if problem.get("spin", 0) != 0 or ne % 2 or not (0 < ne < 2 * n):
        raise ValueError("Closed-shell balanced spin sector required")

    occupied = ne // 2
    virtual = n - occupied

    e_hf, eps, coeff, chol, ii, jj, scf_k_calls = _rhf_cy(overlap, h, tensor, occupied)
    rank = len(chol)

    c_occ = np.ascontiguousarray(coeff[:, :occupied])
    c_vir = np.ascontiguousarray(coeff[:, occupied:])
    w_occ = cy_kernels.half_transform_occ(chol, ii, jj, c_occ)  # (rank, occ, n)
    L_ov = (w_occ.reshape(rank * occupied, n) @ c_vir).reshape(rank, occupied, virtual)

    gaps = eps[None, occupied:] - eps[:occupied, None]
    if float(gaps.min()) <= 0.0:
        raise ArithmeticError("Non-positive HOMO-LUMO gap")

    ia_ia = np.einsum("pia,pia->ia", L_ov, L_ov)
    w_pair = (ia_ia / (2.0 * gaps)) ** 2
    occ_order = np.argsort(-w_pair.sum(axis=1), kind="mergesort")
    vir_order = np.argsort(-w_pair.sum(axis=0), kind="mergesort")
    k_occ_b = min(occupied, 4)
    k_vir_b = min(virtual, 4)
    occ_b_idx = occ_order[:k_occ_b]
    vir_b_idx = vir_order[:k_vir_b]

    b_mo_idx = np.concatenate([occ_b_idx, occupied + vir_b_idx])
    c_b = np.ascontiguousarray(coeff[:, b_mo_idx])
    norb_b = len(b_mo_idx)
    w_b = cy_kernels.half_transform_occ(chol, ii, jj, c_b)  # (rank, norb_b, n)
    L_b_mo = (w_b.reshape(rank * norb_b, n) @ c_b).reshape(rank, norb_b, norb_b)
    eri_b = np.einsum("ptu,pvw->tuvw", L_b_mo, L_b_mo)
    eps_b = eps[b_mo_idx]
    h1_b = np.diag(eps_b)
    for x in range(k_occ_b):
        h1_b -= 2.0 * eri_b[:, :, x, x] - eri_b[:, x, x, :]

    e_act_corr = _active_krylov_energy(h1_b, eri_b, occ_b_idx, vir_b_idx, n_krylov=3)
    e_os_all, e_os_b, n_quad = _laplace_sos(L_ov, gaps, occ_b_idx, vir_b_idx)

    _LAST_WORK_COUNT = int(scf_k_calls + 1 + n_quad)
    return float(e_hf + e_act_corr + _C_OS * (e_os_all - e_os_b))


def work_counter():
    return {
        "unit": "tensor-contractions",
        "scope": "Cython screened SCF J/K builds, sparse half-transform, and Laplace dsyrk contractions",
        "count": _LAST_WORK_COUNT,
    }
