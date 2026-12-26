#include <metal_stdlib>
using namespace metal;

constant uint TG_SIZE = 256;
constant uint TILE = 16;

// Helper: combine two online log-sum-exp states (m1, s1) and (m2, s2).
static inline void lse_combine(thread float& m1, thread float& s1, float m2, float s2) {
    if (s2 == 0.0f) return;
    if (s1 == 0.0f) {
        m1 = m2;
        s1 = s2;
        return;
    }
    if (m2 > m1) {
        s1 = s1 * exp(m1 - m2) + s2;
        m1 = m2;
    } else {
        s1 += s2 * exp(m2 - m1);
    }
}

// One threadgroup per row i in [0, n_rows):
// u[i] = log_a[i] - logsumexp_j(Mr[i * n_cols + j] + v[j])
// If log_a[i] is -inf (zero weight), sets u[i] = -inf.
kernel void sinkhorn_row_lse(
    device const float* Mr [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device const float* log_a [[buffer(2)]],
    device float* u [[buffer(3)]],
    constant uint& n_rows [[buffer(4)]],
    constant uint& n_cols [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_n [[threads_per_threadgroup]]
) {
    if (row >= n_rows) return;
    float la = log_a[row];
    if (!isfinite(la)) {
        if (tid == 0) u[row] = -INFINITY;
        return;
    }

    device const float* mr_row = Mr + uint64_t(row) * uint64_t(n_cols);
    float m_loc = -INFINITY;
    float s_loc = 0.0f;

    for (uint j = tid; j < n_cols; j += tg_n) {
        float vj = v[j];
        if (!isfinite(vj)) continue;
        float val = mr_row[j] + vj;
        if (!isfinite(val)) continue;
        if (s_loc == 0.0f) {
            m_loc = val;
            s_loc = 1.0f;
        } else if (val > m_loc) {
            s_loc = s_loc * exp(m_loc - val) + 1.0f;
            m_loc = val;
        } else {
            s_loc += exp(val - m_loc);
        }
    }

    threadgroup float sm_m[TG_SIZE];
    threadgroup float sm_s[TG_SIZE];
    sm_m[tid] = m_loc;
    sm_s[tid] = s_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float m1 = sm_m[tid];
            float s1 = sm_s[tid];
            lse_combine(m1, s1, sm_m[tid + stride], sm_s[tid + stride]);
            sm_m[tid] = m1;
            sm_s[tid] = s1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float lse = (sm_s[0] > 0.0f) ? (sm_m[0] + log(sm_s[0])) : -INFINITY;
        u[row] = isfinite(lse) ? (la - lse) : 0.0f;
    }
}

// Coalesced column LSE using pre-transposed Mr_T ([n_cols, n_rows] row-major):
// v[j] = log_b[j] - logsumexp_i(Mr_T[j * n_rows + i] + u[i])
kernel void sinkhorn_col_lse(
    device const float* Mr_T [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device const float* log_b [[buffer(2)]],
    device float* v [[buffer(3)]],
    constant uint& n_rows [[buffer(4)]],
    constant uint& n_cols [[buffer(5)]],
    uint col [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_n [[threads_per_threadgroup]]
) {
    if (col >= n_cols) return;
    float lb = log_b[col];
    if (!isfinite(lb)) {
        if (tid == 0) v[col] = -INFINITY;
        return;
    }

    device const float* mr_col = Mr_T + uint64_t(col) * uint64_t(n_rows);
    float m_loc = -INFINITY;
    float s_loc = 0.0f;

    for (uint i = tid; i < n_rows; i += tg_n) {
        float ui = u[i];
        if (!isfinite(ui)) continue;
        float val = mr_col[i] + ui;
        if (!isfinite(val)) continue;
        if (s_loc == 0.0f) {
            m_loc = val;
            s_loc = 1.0f;
        } else if (val > m_loc) {
            s_loc = s_loc * exp(m_loc - val) + 1.0f;
            m_loc = val;
        } else {
            s_loc += exp(val - m_loc);
        }
    }

    threadgroup float sm_m[TG_SIZE];
    threadgroup float sm_s[TG_SIZE];
    sm_m[tid] = m_loc;
    sm_s[tid] = s_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float m1 = sm_m[tid];
            float s1 = sm_s[tid];
            lse_combine(m1, s1, sm_m[tid + stride], sm_s[tid + stride]);
            sm_m[tid] = m1;
            sm_s[tid] = s1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float lse = (sm_s[0] > 0.0f) ? (sm_m[0] + log(sm_s[0])) : -INFINITY;
        v[col] = isfinite(lse) ? (lb - lse) : 0.0f;
    }
}

// Compute per-row marginal error |sum_j exp(Mr[i,j] + u[i] + v[j]) - a[i]|.
kernel void sinkhorn_row_err(
    device const float* Mr [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* a [[buffer(3)]],
    device float* row_err [[buffer(4)]],
    constant uint& n_rows [[buffer(5)]],
    constant uint& n_cols [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_n [[threads_per_threadgroup]]
) {
    if (row >= n_rows) return;
    float ai = a[row];
    float ui = u[row];
    if (ai <= 0.0f || !isfinite(ui)) {
        if (tid == 0) row_err[row] = ai > 0.0f ? ai : 0.0f;
        return;
    }

    device const float* mr_row = Mr + uint64_t(row) * uint64_t(n_cols);
    float s_loc = 0.0f;
    for (uint j = tid; j < n_cols; j += tg_n) {
        float vj = v[j];
        if (!isfinite(vj)) continue;
        s_loc += exp(mr_row[j] + ui + vj);
    }

    threadgroup float sm[TG_SIZE];
    sm[tid] = s_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sm[tid] += sm[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        row_err[row] = fabs(sm[0] - ai);
    }
}

// Materialize transport plan T[i,j] = exp(Mr[i,j] + u[i] + v[j]) and reduce row transport cost <T, C>.
kernel void sinkhorn_plan_cost(
    device const float* C [[buffer(0)]],
    device const float* Mr [[buffer(1)]],
    device const float* u [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device float* T [[buffer(4)]],
    device float* row_cost [[buffer(5)]],
    device float* row_ent [[buffer(6)]],
    constant uint& n_rows [[buffer(7)]],
    constant uint& n_cols [[buffer(8)]],
    constant uint& write_plan [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_n [[threads_per_threadgroup]]
) {
    if (row >= n_rows) return;
    float ui = u[row];
    device const float* c_row = C + uint64_t(row) * uint64_t(n_cols);
    device const float* mr_row = Mr + uint64_t(row) * uint64_t(n_cols);
    device float* t_row = T + uint64_t(row) * uint64_t(n_cols);

    float cost_loc = 0.0f;
    float ent_loc = 0.0f;
    for (uint j = tid; j < n_cols; j += tg_n) {
        float vj = v[j];
        float log_t = (isfinite(ui) && isfinite(vj)) ? (mr_row[j] + ui + vj) : -INFINITY;
        float t = isfinite(log_t) ? exp(log_t) : 0.0f;
        if (write_plan != 0) t_row[j] = t;
        cost_loc += t * c_row[j];
        if (t > 0.0f) {
            ent_loc += t * (log_t - 1.0f);
        }
    }

    threadgroup float sm_c[TG_SIZE];
    threadgroup float sm_e[TG_SIZE];
    sm_c[tid] = cost_loc;
    sm_e[tid] = ent_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sm_c[tid] += sm_c[tid + stride];
            sm_e[tid] += sm_e[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        row_cost[row] = sm_c[0];
        row_ent[row] = sm_e[0];
    }
}

// Compute Mr[i] = -C[i] * inv_eps.
kernel void scale_neg_inv_eps(
    device const float* C [[buffer(0)]],
    device float* Mr [[buffer(1)]],
    constant float& inv_eps [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < total) {
        Mr[idx] = -C[idx] * inv_eps;
    }
}

// Tiled 16x16 matrix transpose: Out[j, i] = In[i, j], In is [n_rows, n_cols].
kernel void transpose_f32(
    device const float* In [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant uint& n_rows [[buffer(2)]],
    constant uint& n_cols [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float tile[TILE][TILE + 1];

    uint in_row = gid.y * TILE + tid.y;
    uint in_col = gid.x * TILE + tid.x;
    if (in_row < n_rows && in_col < n_cols) {
        tile[tid.y][tid.x] = In[uint64_t(in_row) * uint64_t(n_cols) + in_col];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_row = gid.x * TILE + tid.y;
    uint out_col = gid.y * TILE + tid.x;
    if (out_row < n_cols && out_col < n_rows) {
        Out[uint64_t(out_row) * uint64_t(n_rows) + out_col] = tile[tid.x][tid.y];
    }
}

// Tiled 16x16 matrix multiply for GW factorization:
// Out[M, N] = A[M, K] * (trans_b ? B^T[K, N] : B[K, N]).
kernel void gw_cost_matmul(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& trans_b [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float As[TILE][TILE];
    threadgroup float Bs[TILE][TILE];

    uint row = gid.y * TILE + tid.y;
    uint col = gid.x * TILE + tid.x;

    float acc = 0.0f;
    uint num_tiles = (K + TILE - 1) / TILE;

    for (uint t = 0; t < num_tiles; ++t) {
        uint a_col = t * TILE + tid.x;
        uint b_k = t * TILE + tid.y;

        As[tid.y][tid.x] = (row < M && a_col < K) ? A[uint64_t(row) * uint64_t(K) + a_col] : 0.0f;
        if (trans_b != 0) {
            // B has shape [N, K]; we want B[col, b_k]
            Bs[tid.y][tid.x] = (col < N && b_k < K) ? B[uint64_t(col) * uint64_t(K) + b_k] : 0.0f;
        } else {
            // B has shape [K, N]; we want B[b_k, col]
            Bs[tid.y][tid.x] = (b_k < K && col < N) ? B[uint64_t(b_k) * uint64_t(N) + col] : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; ++k) {
            acc += As[tid.y][k] * Bs[k][tid.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < M && col < N) {
        Out[uint64_t(row) * uint64_t(N) + col] = acc;
    }
}

// Combine GW pseudo-cost matrix (symmetric square loss):
// cost[i,j] = c1_sq_p[i] + c2_sq_q[j] - 2.0f * prod[i,j]  (used for gw_dist = <cost, T>)
// Mr[i,j]   = -(2.0f * cost[i,j]) * inv_eps                (gradient factor of 2 for Sinkhorn step)
kernel void gw_cost_combine(
    device const float* c1_sq_p [[buffer(0)]],
    device const float* c2_sq_q [[buffer(1)]],
    device const float* prod [[buffer(2)]],
    device float* cost [[buffer(3)]],
    device float* Mr [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    constant uint& m [[buffer(6)]],
    constant float& inv_eps [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint i = pos.y;
    uint j = pos.x;
    if (i >= n || j >= m) return;
    uint64_t idx = uint64_t(i) * uint64_t(m) + j;
    float c = c1_sq_p[i] + c2_sq_q[j] - 2.0f * prod[idx];
    cost[idx] = c;
    Mr[idx] = -(2.0f * c) * inv_eps;
}

// Compute updated plan T[i,j] = exp(Mr[i,j] + u[i] + v[j]), row GW loss, and
// row sum of squared difference (T[i,j] - T_prev[i,j])^2; updates T_prev in place.
kernel void gw_plan_and_diff(
    device const float* cost [[buffer(0)]],
    device const float* Mr [[buffer(1)]],
    device const float* u [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device float* T [[buffer(4)]],
    device float* row_loss [[buffer(5)]],
    device float* row_diff_sq [[buffer(6)]],
    constant uint& n_rows [[buffer(7)]],
    constant uint& n_cols [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_n [[threads_per_threadgroup]]
) {
    if (row >= n_rows) return;
    float ui = u[row];
    device const float* c_row = cost + uint64_t(row) * uint64_t(n_cols);
    device const float* mr_row = Mr + uint64_t(row) * uint64_t(n_cols);
    device float* t_row = T + uint64_t(row) * uint64_t(n_cols);

    float loss_loc = 0.0f;
    float diff_loc = 0.0f;
    for (uint j = tid; j < n_cols; j += tg_n) {
        float vj = v[j];
        float log_t = (isfinite(ui) && isfinite(vj)) ? (mr_row[j] + ui + vj) : -INFINITY;
        float t_new = isfinite(log_t) ? exp(log_t) : 0.0f;
        float t_old = t_row[j];
        t_row[j] = t_new;
        loss_loc += t_new * c_row[j];
        float d = t_new - t_old;
        diff_loc += d * d;
    }

    threadgroup float sm_l[TG_SIZE];
    threadgroup float sm_d[TG_SIZE];
    sm_l[tid] = loss_loc;
    sm_d[tid] = diff_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sm_l[tid] += sm_l[tid + stride];
            sm_d[tid] += sm_d[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        row_loss[row] = sm_l[0];
        row_diff_sq[row] = sm_d[0];
    }
}

// Combine FGW pseudo-cost matrix (symmetric square loss):
// tens[i,j] = c1_sq_p[i] + c2_sq_q[j] - 2.0f * prod[i,j]
// grad[i,j] = (1.0f - alpha) * M[i,j] + 2.0f * alpha * tens[i,j]
// PGD (ppa_mode == 0): Mr[i,j] = -grad[i,j] * inv_eps
// PPA (ppa_mode != 0): Mr[i,j] = -grad[i,j] * inv_eps + prev_log_t[i,j]
kernel void fgw_cost_combine(
    device const float* c1_sq_p [[buffer(0)]],
    device const float* c2_sq_q [[buffer(1)]],
    device const float* prod [[buffer(2)]],
    device const float* M [[buffer(3)]],
    device float* gw_tens [[buffer(4)]],
    device float* Mr [[buffer(5)]],
    device const float* prev_log_t [[buffer(6)]],
    constant uint& n [[buffer(7)]],
    constant uint& m [[buffer(8)]],
    constant float& alpha [[buffer(9)]],
    constant float& inv_eps [[buffer(10)]],
    constant uint& ppa_mode [[buffer(11)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint i = pos.y;
    uint j = pos.x;
    if (i >= n || j >= m) return;
    uint64_t idx = uint64_t(i) * uint64_t(m) + j;
    float tens = c1_sq_p[i] + c2_sq_q[j] - 2.0f * prod[idx];
    float grad = (1.0f - alpha) * M[idx] + (2.0f * alpha) * tens;
    gw_tens[idx] = tens;
    float mr_val = -grad * inv_eps;
    if (ppa_mode != 0) {
        mr_val += prev_log_t[idx];
    }
    Mr[idx] = mr_val;
}

// Compute updated FGW plan T[i,j] = exp(Mr[i,j] + u[i] + v[j]), optionally store
// log_t[i,j] = Mr[i,j] + u[i] + v[j] (for PPA), and reduce row sum of squared
// differences (T_new - T_old)^2; updates T in place.
kernel void fgw_plan_and_diff(
    device const float* Mr [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* T [[buffer(3)]],
    device float* log_t_out [[buffer(4)]],
    device float* row_diff_sq [[buffer(5)]],
    constant uint& n_rows [[buffer(6)]],
    constant uint& n_cols [[buffer(7)]],
    constant uint& write_log_t [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_n [[threads_per_threadgroup]]
) {
    if (row >= n_rows) return;
    float ui = u[row];
    device const float* mr_row = Mr + uint64_t(row) * uint64_t(n_cols);
    device float* t_row = T + uint64_t(row) * uint64_t(n_cols);
    device float* lt_row = log_t_out + uint64_t(row) * uint64_t(n_cols);

    float diff_loc = 0.0f;
    for (uint j = tid; j < n_cols; j += tg_n) {
        float vj = v[j];
        float log_t = (isfinite(ui) && isfinite(vj)) ? (mr_row[j] + ui + vj) : -INFINITY;
        float t_new = isfinite(log_t) ? exp(log_t) : 0.0f;
        float t_old = t_row[j];
        t_row[j] = t_new;
        if (write_log_t != 0) lt_row[j] = log_t;
        float d = t_new - t_old;
        diff_loc += d * d;
    }

    threadgroup float sm_d[TG_SIZE];
    sm_d[tid] = diff_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sm_d[tid] += sm_d[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        row_diff_sq[row] = sm_d[0];
    }
}

// Compute pairwise squared Euclidean distance matrix:
// D[i, j] = sum_{d=0..dim-1} (X[i * dim + d] - Y[j * dim + d])^2
kernel void pairwise_dist_sq(
    device const float* X [[buffer(0)]],
    device const float* Y [[buffer(1)]],
    device float* D [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& m [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint i = pos.y;
    uint j = pos.x;
    if (i >= n || j >= m) return;

    device const float* xi = X + uint64_t(i) * uint64_t(dim);
    device const float* yj = Y + uint64_t(j) * uint64_t(dim);
    float acc = 0.0f;
    for (uint d = 0; d < dim; ++d) {
        float diff = xi[d] - yj[d];
        acc += diff * diff;
    }
    D[uint64_t(i) * uint64_t(m) + j] = acc;
}
