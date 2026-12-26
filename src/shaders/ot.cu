// Entropic Sinkhorn Optimal Transport & Gromov-Wasserstein CUDA kernels.
// Ported 1:1 from src/shaders/ot.metal.

#define TG_SIZE 256
#define TILE 16

static __device__ __forceinline__ float neg_inf_f() {
    return -__int_as_float(0x7f800000);
}

static __device__ __forceinline__ void lse_combine(float &m1, float &s1, float m2, float s2) {
    if (s2 == 0.0f) return;
    if (s1 == 0.0f) {
        m1 = m2;
        s1 = s2;
        return;
    }
    if (m2 > m1) {
        s1 = s1 * expf(m1 - m2) + s2;
        m1 = m2;
    } else {
        s1 += s2 * expf(m2 - m1);
    }
}

extern "C" __global__ void sinkhorn_row_lse(
    const float *__restrict__ Mr,
    const float *__restrict__ v,
    const float *__restrict__ log_a,
    float       *__restrict__ u,
    unsigned int n_rows,
    unsigned int n_cols
) {
    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int tg_n = blockDim.x;
    if (row >= n_rows) return;

    const float la = log_a[row];
    if (!isfinite(la)) {
        if (tid == 0) u[row] = neg_inf_f();
        return;
    }

    const float *mr_row = Mr + (unsigned long long)row * (unsigned long long)n_cols;
    float m_loc = neg_inf_f();
    float s_loc = 0.0f;

    for (unsigned int j = tid; j < n_cols; j += tg_n) {
        float vj = v[j];
        if (!isfinite(vj)) continue;
        float val = mr_row[j] + vj;
        if (!isfinite(val)) continue;
        if (s_loc == 0.0f) {
            m_loc = val;
            s_loc = 1.0f;
        } else if (val > m_loc) {
            s_loc = s_loc * expf(m_loc - val) + 1.0f;
            m_loc = val;
        } else {
            s_loc += expf(val - m_loc);
        }
    }

    __shared__ float sm_m[TG_SIZE];
    __shared__ float sm_s[TG_SIZE];
    sm_m[tid] = m_loc;
    sm_s[tid] = s_loc;
    __syncthreads();

    for (unsigned int stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float m1 = sm_m[tid];
            float s1 = sm_s[tid];
            lse_combine(m1, s1, sm_m[tid + stride], sm_s[tid + stride]);
            sm_m[tid] = m1;
            sm_s[tid] = s1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float lse = (sm_s[0] > 0.0f) ? (sm_m[0] + logf(sm_s[0])) : neg_inf_f();
        u[row] = isfinite(lse) ? (la - lse) : 0.0f;
    }
}

extern "C" __global__ void sinkhorn_col_lse(
    const float *__restrict__ Mr_T,
    const float *__restrict__ u,
    const float *__restrict__ log_b,
    float       *__restrict__ v,
    unsigned int n_rows,
    unsigned int n_cols
) {
    const unsigned int col = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int tg_n = blockDim.x;
    if (col >= n_cols) return;

    const float lb = log_b[col];
    if (!isfinite(lb)) {
        if (tid == 0) v[col] = neg_inf_f();
        return;
    }

    const float *mr_col = Mr_T + (unsigned long long)col * (unsigned long long)n_rows;
    float m_loc = neg_inf_f();
    float s_loc = 0.0f;

    for (unsigned int i = tid; i < n_rows; i += tg_n) {
        float ui = u[i];
        if (!isfinite(ui)) continue;
        float val = mr_col[i] + ui;
        if (!isfinite(val)) continue;
        if (s_loc == 0.0f) {
            m_loc = val;
            s_loc = 1.0f;
        } else if (val > m_loc) {
            s_loc = s_loc * expf(m_loc - val) + 1.0f;
            m_loc = val;
        } else {
            s_loc += expf(val - m_loc);
        }
    }

    __shared__ float sm_m[TG_SIZE];
    __shared__ float sm_s[TG_SIZE];
    sm_m[tid] = m_loc;
    sm_s[tid] = s_loc;
    __syncthreads();

    for (unsigned int stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float m1 = sm_m[tid];
            float s1 = sm_s[tid];
            lse_combine(m1, s1, sm_m[tid + stride], sm_s[tid + stride]);
            sm_m[tid] = m1;
            sm_s[tid] = s1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float lse = (sm_s[0] > 0.0f) ? (sm_m[0] + logf(sm_s[0])) : neg_inf_f();
        v[col] = isfinite(lse) ? (lb - lse) : 0.0f;
    }
}

extern "C" __global__ void sinkhorn_row_err(
    const float *__restrict__ Mr,
    const float *__restrict__ u,
    const float *__restrict__ v,
    const float *__restrict__ a,
    float       *__restrict__ row_err,
    unsigned int n_rows,
    unsigned int n_cols
) {
    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int tg_n = blockDim.x;
    if (row >= n_rows) return;

    const float ai = a[row];
    const float ui = u[row];
    if (ai <= 0.0f || !isfinite(ui)) {
        if (tid == 0) row_err[row] = ai > 0.0f ? ai : 0.0f;
        return;
    }

    const float *mr_row = Mr + (unsigned long long)row * (unsigned long long)n_cols;
    float s_loc = 0.0f;
    for (unsigned int j = tid; j < n_cols; j += tg_n) {
        float vj = v[j];
        if (!isfinite(vj)) continue;
        s_loc += expf(mr_row[j] + ui + vj);
    }

    __shared__ float sm[TG_SIZE];
    sm[tid] = s_loc;
    __syncthreads();
    for (unsigned int stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sm[tid] += sm[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        row_err[row] = fabsf(sm[0] - ai);
    }
}

extern "C" __global__ void sinkhorn_plan_cost(
    const float *__restrict__ C,
    const float *__restrict__ Mr,
    const float *__restrict__ u,
    const float *__restrict__ v,
    float       *__restrict__ T,
    float       *__restrict__ row_cost,
    float       *__restrict__ row_ent,
    unsigned int n_rows,
    unsigned int n_cols,
    unsigned int write_plan
) {
    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int tg_n = blockDim.x;
    if (row >= n_rows) return;

    const float ui = u[row];
    const float *c_row = C + (unsigned long long)row * (unsigned long long)n_cols;
    const float *mr_row = Mr + (unsigned long long)row * (unsigned long long)n_cols;
    float *t_row = T + (unsigned long long)row * (unsigned long long)n_cols;

    float cost_loc = 0.0f;
    float ent_loc = 0.0f;
    for (unsigned int j = tid; j < n_cols; j += tg_n) {
        float vj = v[j];
        float log_t = (isfinite(ui) && isfinite(vj)) ? (mr_row[j] + ui + vj) : neg_inf_f();
        float t = isfinite(log_t) ? expf(log_t) : 0.0f;
        if (write_plan != 0u) t_row[j] = t;
        cost_loc += t * c_row[j];
        if (t > 0.0f) {
            ent_loc += t * (log_t - 1.0f);
        }
    }

    __shared__ float sm_c[TG_SIZE];
    __shared__ float sm_e[TG_SIZE];
    sm_c[tid] = cost_loc;
    sm_e[tid] = ent_loc;
    __syncthreads();
    for (unsigned int stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sm_c[tid] += sm_c[tid + stride];
            sm_e[tid] += sm_e[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        row_cost[row] = sm_c[0];
        row_ent[row] = sm_e[0];
    }
}

extern "C" __global__ void scale_neg_inv_eps(
    const float *__restrict__ C,
    float       *__restrict__ Mr,
    float inv_eps,
    unsigned int total
) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        Mr[idx] = -C[idx] * inv_eps;
    }
}

extern "C" __global__ void transpose_f32(
    const float *__restrict__ In,
    float       *__restrict__ Out,
    unsigned int n_rows,
    unsigned int n_cols
) {
    __shared__ float tile[TILE][TILE + 1];

    const unsigned int in_row = blockIdx.y * TILE + threadIdx.y;
    const unsigned int in_col = blockIdx.x * TILE + threadIdx.x;
    if (in_row < n_rows && in_col < n_cols) {
        tile[threadIdx.y][threadIdx.x] = In[(unsigned long long)in_row * (unsigned long long)n_cols + in_col];
    }
    __syncthreads();

    const unsigned int out_row = blockIdx.x * TILE + threadIdx.y;
    const unsigned int out_col = blockIdx.y * TILE + threadIdx.x;
    if (out_row < n_cols && out_col < n_rows) {
        Out[(unsigned long long)out_row * (unsigned long long)n_rows + out_col] = tile[threadIdx.x][threadIdx.y];
    }
}

extern "C" __global__ void gw_cost_matmul(
    const float *__restrict__ A,
    const float *__restrict__ B,
    float       *__restrict__ Out,
    unsigned int M,
    unsigned int K,
    unsigned int N,
    unsigned int trans_b
) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const unsigned int row = blockIdx.y * TILE + threadIdx.y;
    const unsigned int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;
    const unsigned int num_tiles = (K + TILE - 1u) / TILE;

    for (unsigned int t = 0; t < num_tiles; ++t) {
        const unsigned int a_col = t * TILE + threadIdx.x;
        const unsigned int b_k = t * TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[(unsigned long long)row * (unsigned long long)K + a_col] : 0.0f;
        if (trans_b != 0u) {
            Bs[threadIdx.y][threadIdx.x] = (col < N && b_k < K) ? B[(unsigned long long)col * (unsigned long long)K + b_k] : 0.0f;
        } else {
            Bs[threadIdx.y][threadIdx.x] = (b_k < K && col < N) ? B[(unsigned long long)b_k * (unsigned long long)N + col] : 0.0f;
        }

        __syncthreads();
        for (unsigned int k = 0; k < TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        Out[(unsigned long long)row * (unsigned long long)N + col] = acc;
    }
}

extern "C" __global__ void gw_cost_combine(
    const float *__restrict__ c1_sq_p,
    const float *__restrict__ c2_sq_q,
    const float *__restrict__ prod,
    float       *__restrict__ cost,
    float       *__restrict__ Mr,
    unsigned int n,
    unsigned int m,
    float inv_eps
) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= m) return;
    const unsigned long long idx = (unsigned long long)i * (unsigned long long)m + j;
    const float c = c1_sq_p[i] + c2_sq_q[j] - 2.0f * prod[idx];
    cost[idx] = c;
    Mr[idx] = -(2.0f * c) * inv_eps;
}

extern "C" __global__ void gw_plan_and_diff(
    const float *__restrict__ cost,
    const float *__restrict__ Mr,
    const float *__restrict__ u,
    const float *__restrict__ v,
    float       *__restrict__ T,
    float       *__restrict__ row_loss,
    float       *__restrict__ row_diff_sq,
    unsigned int n_rows,
    unsigned int n_cols
) {
    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int tg_n = blockDim.x;
    if (row >= n_rows) return;

    const float ui = u[row];
    const float *c_row = cost + (unsigned long long)row * (unsigned long long)n_cols;
    const float *mr_row = Mr + (unsigned long long)row * (unsigned long long)n_cols;
    float *t_row = T + (unsigned long long)row * (unsigned long long)n_cols;

    float loss_loc = 0.0f;
    float diff_loc = 0.0f;
    for (unsigned int j = tid; j < n_cols; j += tg_n) {
        float vj = v[j];
        float log_t = (isfinite(ui) && isfinite(vj)) ? (mr_row[j] + ui + vj) : neg_inf_f();
        float t_new = isfinite(log_t) ? expf(log_t) : 0.0f;
        float t_old = t_row[j];
        t_row[j] = t_new;
        loss_loc += t_new * c_row[j];
        float d = t_new - t_old;
        diff_loc += d * d;
    }

    __shared__ float sm_l[TG_SIZE];
    __shared__ float sm_d[TG_SIZE];
    sm_l[tid] = loss_loc;
    sm_d[tid] = diff_loc;
    __syncthreads();
    for (unsigned int stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sm_l[tid] += sm_l[tid + stride];
            sm_d[tid] += sm_d[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        row_loss[row] = sm_l[0];
        row_diff_sq[row] = sm_d[0];
    }
}

extern "C" __global__ void fgw_cost_combine(
    const float *__restrict__ c1_sq_p,
    const float *__restrict__ c2_sq_q,
    const float *__restrict__ prod,
    const float *__restrict__ M,
    float       *__restrict__ gw_tens,
    float       *__restrict__ Mr,
    const float *__restrict__ prev_log_t,
    unsigned int n,
    unsigned int m,
    float alpha,
    float inv_eps,
    unsigned int ppa_mode
) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= m) return;
    const unsigned long long idx = (unsigned long long)i * (unsigned long long)m + j;
    const float tens = c1_sq_p[i] + c2_sq_q[j] - 2.0f * prod[idx];
    const float grad = (1.0f - alpha) * M[idx] + (2.0f * alpha) * tens;
    gw_tens[idx] = tens;
    float mr_val = -grad * inv_eps;
    if (ppa_mode != 0u) {
        mr_val += prev_log_t[idx];
    }
    Mr[idx] = mr_val;
}

extern "C" __global__ void fgw_plan_and_diff(
    const float *__restrict__ Mr,
    const float *__restrict__ u,
    const float *__restrict__ v,
    float       *__restrict__ T,
    float       *__restrict__ log_t_out,
    float       *__restrict__ row_diff_sq,
    unsigned int n_rows,
    unsigned int n_cols,
    unsigned int write_log_t
) {
    const unsigned int row = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int tg_n = blockDim.x;
    if (row >= n_rows) return;

    const float ui = u[row];
    const float *mr_row = Mr + (unsigned long long)row * (unsigned long long)n_cols;
    float *t_row = T + (unsigned long long)row * (unsigned long long)n_cols;
    float *lt_row = log_t_out + (unsigned long long)row * (unsigned long long)n_cols;

    float diff_loc = 0.0f;
    for (unsigned int j = tid; j < n_cols; j += tg_n) {
        float vj = v[j];
        float log_t = (isfinite(ui) && isfinite(vj)) ? (mr_row[j] + ui + vj) : neg_inf_f();
        float t_new = isfinite(log_t) ? expf(log_t) : 0.0f;
        float t_old = t_row[j];
        t_row[j] = t_new;
        if (write_log_t != 0u) lt_row[j] = log_t;
        float d = t_new - t_old;
        diff_loc += d * d;
    }

    __shared__ float sm_d[TG_SIZE];
    sm_d[tid] = diff_loc;
    __syncthreads();
    for (unsigned int stride = tg_n >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sm_d[tid] += sm_d[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        row_diff_sq[row] = sm_d[0];
    }
}

extern "C" __global__ void pairwise_dist_sq(
    const float *__restrict__ X,
    const float *__restrict__ Y,
    float       *__restrict__ D,
    unsigned int n,
    unsigned int m,
    unsigned int dim
) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= m) return;

    const float *xi = X + (unsigned long long)i * (unsigned long long)dim;
    const float *yj = Y + (unsigned long long)j * (unsigned long long)dim;
    float acc = 0.0f;
    for (unsigned int d = 0; d < dim; ++d) {
        float diff = xi[d] - yj[d];
        acc += diff * diff;
    }
    D[(unsigned long long)i * (unsigned long long)m + j] = acc;
}
