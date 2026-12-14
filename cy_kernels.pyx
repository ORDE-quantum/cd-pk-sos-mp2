# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Deterministic O(N^4) Cython kernels for Schwarz-screened pivoted Cholesky, J/K, and sparse half-transform."""
from libc.math cimport sqrt
import numpy as np
cimport numpy as cnp

cnp.import_array()


def pivoted_cholesky_screened(
    const double[:, :, :, ::1] tensor,
    double thresh=1e-12,
    double pair_thresh=1e-24,
    int max_rank_mult=4,
):
    """Schwarz-screened pivoted Cholesky directly from 4D ERI tensor (no 4D copies)."""
    cdef Py_ssize_t n = tensor.shape[0]
    cdef Py_ssize_t max_pairs = n * (n + 1) // 2
    cdef cnp.ndarray[cnp.int64_t, ndim=1] ii_all = np.empty(max_pairs, dtype=np.int64)
    cdef cnp.ndarray[cnp.int64_t, ndim=1] jj_all = np.empty(max_pairs, dtype=np.int64)
    cdef cnp.ndarray[double, ndim=1] d_all = np.empty(max_pairs, dtype=np.float64)

    cdef Py_ssize_t i, j, idx = 0
    cdef double val, max_d = 0.0
    with nogil:
        for i in range(n):
            for j in range(i + 1):
                val = tensor[i, j, i, j]
                ii_all[idx] = i
                jj_all[idx] = j
                d_all[idx] = val
                if val > max_d:
                    max_d = val
                idx += 1

    if max_d <= 0.0:
        raise ArithmeticError("Non-positive ERI diagonal")

    cdef Py_ssize_t k_sig = 0
    cdef cnp.ndarray[cnp.int64_t, ndim=1] ii_arr = np.empty(max_pairs, dtype=np.int64)
    cdef cnp.ndarray[cnp.int64_t, ndim=1] jj_arr = np.empty(max_pairs, dtype=np.int64)
    cdef cnp.ndarray[double, ndim=1] diag_arr = np.empty(max_pairs, dtype=np.float64)
    with nogil:
        for idx in range(max_pairs):
            if d_all[idx] * max_d > pair_thresh:
                ii_arr[k_sig] = ii_all[idx]
                jj_arr[k_sig] = jj_all[idx]
                diag_arr[k_sig] = d_all[idx]
                k_sig += 1

    ii_arr = ii_arr[:k_sig]
    jj_arr = jj_arr[:k_sig]
    diag_arr = diag_arr[:k_sig]

    cdef long[::1] ii = ii_arr
    cdef long[::1] jj = jj_arr
    cdef double[::1] diag = diag_arr

    cdef Py_ssize_t limit = max_rank_mult * n
    if k_sig < limit:
        limit = k_sig

    cdef cnp.ndarray[double, ndim=2] chol_arr = np.empty((limit, k_sig), dtype=np.float64)
    cdef double[:, ::1] chol = chol_arr

    cdef bint use_vsig = k_sig <= 16 * n
    cdef cnp.ndarray[double, ndim=2] v_sig_arr
    cdef double[:, ::1] v_sig
    if use_vsig:
        v_sig_arr = np.empty((k_sig, k_sig), dtype=np.float64)
        v_sig = v_sig_arr
        with nogil:
            for i in range(k_sig):
                for j in range(i, k_sig):
                    val = tensor[ii[i], jj[i], ii[j], jj[j]]
                    v_sig[i, j] = val
                    v_sig[j, i] = val
    else:
        v_sig_arr = np.empty((0, 0), dtype=np.float64)
        v_sig = v_sig_arr

    cdef Py_ssize_t r, piv, s, rank = 0
    cdef Py_ssize_t ip, jp
    cdef double inv_s, dot, best, dval
    cdef cnp.ndarray[double, ndim=1] col_arr = np.empty(k_sig, dtype=np.float64)
    cdef double[::1] col = col_arr

    with nogil:
        for r in range(limit):
            piv = 0
            best = diag[0]
            for j in range(1, k_sig):
                if diag[j] > best:
                    best = diag[j]
                    piv = j
            if best <= thresh:
                break
            inv_s = 1.0 / sqrt(best)
            if use_vsig:
                for j in range(k_sig):
                    col[j] = v_sig[piv, j]
            else:
                ip = ii[piv]
                jp = jj[piv]
                for j in range(k_sig):
                    col[j] = tensor[ii[j], jj[j], ip, jp]
            for s in range(r):
                dot = chol[s, piv]
                if dot != 0.0:
                    for j in range(k_sig):
                        col[j] -= dot * chol[s, j]
            for j in range(k_sig):
                dval = col[j] * inv_s
                chol[r, j] = dval
                diag[j] -= dval * dval
            diag[piv] = 0.0
            rank += 1

    return np.ascontiguousarray(chol_arr[:rank]), ii_arr, jj_arr, (v_sig_arr if use_vsig else None)


def build_jk_directed(
    const double[:, ::1] v_dir,
    const long[::1] u_offsets,
    const long[::1] u_present,
    const long[::1] v_dir_idx,
    const double[:, ::1] D,
    const double[:, ::1] v_sig,
    const long[::1] ii,
    const long[::1] jj,
    const cnp.uint8_t[::1] off_mask,
    double[:, ::1] J_mat,
    double[:, ::1] K_mat,
):
    """Exact Schwarz-screened J and K matrices in a single deterministic nogil pass."""
    cdef Py_ssize_t n_u = u_present.shape[0]
    cdef Py_ssize_t k_dir = v_dir.shape[0]
    cdef Py_ssize_t k_sig = v_sig.shape[0]
    cdef Py_ssize_t n = D.shape[0]
    cdef Py_ssize_t ia, ib, a, b, ua, ub, a_end, b_end, p, q, va
    cdef double acc, jval

    cdef cnp.ndarray[double, ndim=1] d_pack_arr = np.empty(k_sig, dtype=np.float64)
    cdef cnp.ndarray[double, ndim=1] j_pack_arr = np.empty(k_sig, dtype=np.float64)
    cdef double[::1] d_pack = d_pack_arr
    cdef double[::1] j_pack = j_pack_arr

    with nogil:
        for a in range(k_sig):
            d_pack[a] = D[ii[a], jj[a]] * (2.0 if off_mask[a] else 1.0)
        for a in range(k_sig):
            acc = 0.0
            for b in range(k_sig):
                acc += v_sig[a, b] * d_pack[b]
            j_pack[a] = acc
        for a in range(n):
            for b in range(n):
                J_mat[a, b] = 0.0
                K_mat[a, b] = 0.0
        for a in range(k_sig):
            jval = j_pack[a]
            J_mat[ii[a], jj[a]] = jval
            J_mat[jj[a], ii[a]] = jval

        for ia in range(n_u):
            ua = u_present[ia]
            a = u_offsets[ia]
            a_end = u_offsets[ia + 1]
            for ib in range(ia, n_u):
                ub = u_present[ib]
                b = u_offsets[ib]
                b_end = u_offsets[ib + 1]
                acc = 0.0
                for p in range(a, a_end):
                    va = v_dir_idx[p]
                    for q in range(b, b_end):
                        acc += v_dir[p, q] * D[va, v_dir_idx[q]]
                acc *= 0.5
                K_mat[ua, ub] = acc
                K_mat[ub, ua] = acc


def half_transform_occ(
    const double[:, ::1] chol,
    const long[::1] ii,
    const long[::1] jj,
    const double[:, ::1] C_occ,
):
    """Compute W_occ[p, i, u] = sum_v L[p, u, v] * C_occ[v, i] directly from sparse AO Cholesky."""
    cdef Py_ssize_t rank = chol.shape[0]
    cdef Py_ssize_t k_sig = chol.shape[1]
    cdef Py_ssize_t n = C_occ.shape[0]
    cdef Py_ssize_t occ = C_occ.shape[1]
    cdef cnp.ndarray[double, ndim=3] w_arr = np.zeros((rank, occ, n), dtype=np.float64)
    cdef double[:, :, ::1] W = w_arr

    cdef Py_ssize_t p, k, u, v, i
    cdef double val
    with nogil:
        for p in range(rank):
            for k in range(k_sig):
                u = ii[k]
                v = jj[k]
                val = chol[p, k]
                if u == v:
                    for i in range(occ):
                        W[p, i, u] += val * C_occ[v, i]
                else:
                    for i in range(occ):
                        W[p, i, u] += val * C_occ[v, i]
                        W[p, i, v] += val * C_occ[u, i]
    return w_arr
