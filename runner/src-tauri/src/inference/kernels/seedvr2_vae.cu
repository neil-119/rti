// Pure-CUDA kernels for the SeedVR2 3D Causal EMA Video VAE (NTHWC / BF16 fast path).
// Compiled to PTX at build time via nvcc (--ptx -O3 -arch=compute_80).
// Zero cuDNN, zero Python, strictly safetensors weights.

#include <cuda_bf16.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// 1. Layout Conversions: [B, C, T, H, W] <-> [B, T, H, W, C] (BF16)
// ---------------------------------------------------------------------------

extern "C" __global__ void ncthw_to_nthwc_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int B, int C, int T, int H, int W
) {
    size_t total = (size_t)B * T * H * W * C;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        size_t tmp = idx;
        int c = (int)(tmp % C); tmp /= C;
        int w = (int)(tmp % W); tmp /= W;
        int h = (int)(tmp % H); tmp /= H;
        int t = (int)(tmp % T); tmp /= T;
        int b = (int)tmp;
        size_t src_idx = ((((size_t)b * C + c) * T + t) * H + h) * W + w;
        dst[idx] = __ldg(src + src_idx);
    }
}

extern "C" __global__ void nthwc_to_ncthw_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int B, int C, int T, int H, int W
) {
    size_t total = (size_t)B * C * T * H * W;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        size_t tmp = idx;
        int w = (int)(tmp % W); tmp /= W;
        int h = (int)(tmp % H); tmp /= H;
        int t = (int)(tmp % T); tmp /= T;
        int c = (int)(tmp % C); tmp /= C;
        int b = (int)tmp;
        size_t src_idx = ((((size_t)b * T + t) * H + h) * W + w) * C + c;
        dst[idx] = __ldg(src + src_idx);
    }
}

// ---------------------------------------------------------------------------
// 2. Coalesced Per-Frame 2D GroupNorm + Optional Fused SiLU on [T, H, W, C]
//    Uses FP64 reduction registers + atomicAdd(double*) for 15-digit precision
//    and 100% coalesced warp reads (~220 GB/s on GB10).
// ---------------------------------------------------------------------------

extern "C" __global__ void gn_nthwc_stats_g32_bf16(
    const __nv_bfloat16* __restrict__ X, // [T, HW, C]
    double* __restrict__ stats,          // [T, 32, 2] zeroed before launch
    int T, int HW, int C
) {
    int g = threadIdx.x; // 0..31 (one full warp = all 32 groups!)
    int wid = threadIdx.y; // 0..7
    int t = blockIdx.y;
    if (t >= T) return;

    int c_per_g = C >> 5;
    int warp_global = blockIdx.x * blockDim.y + wid;
    int num_warps = gridDim.x * blockDim.y;

    double sum = 0.0;
    double sum_sq = 0.0;
    const __nv_bfloat16* X_t = X + (size_t)t * HW * C + (size_t)g * c_per_g;

    if (c_per_g == 4) {
        for (int p = warp_global; p < HW; p += num_warps) {
            uint2 raw = __ldg(reinterpret_cast<const uint2*>(X_t + (size_t)p * C));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            double v0 = (double)f0.x, v1 = (double)f0.y, v2 = (double)f1.x, v3 = (double)f1.y;
            sum += v0 + v1 + v2 + v3;
            sum_sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        }
    } else if (c_per_g == 8) {
        for (int p = warp_global; p < HW; p += num_warps) {
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(X_t + (size_t)p * C));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int v = 0; v < 4; v++) {
                float2 f = __bfloat1622float2(b2[v]);
                double x0 = (double)f.x, x1 = (double)f.y;
                sum += x0 + x1;
                sum_sq += x0 * x0 + x1 * x1;
            }
        }
    } else if ((c_per_g & 7) == 0) {
        for (int p = warp_global; p < HW; p += num_warps) {
            const __nv_bfloat16* px = X_t + (size_t)p * C;
            for (int c = 0; c < c_per_g; c += 8) {
                uint4 raw = __ldg(reinterpret_cast<const uint4*>(px + c));
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                #pragma unroll
                for (int v = 0; v < 4; v++) {
                    float2 f = __bfloat1622float2(b2[v]);
                    double x0 = (double)f.x, x1 = (double)f.y;
                    sum += x0 + x1;
                    sum_sq += x0 * x0 + x1 * x1;
                }
            }
        }
    } else {
        for (int p = warp_global; p < HW; p += num_warps) {
            const __nv_bfloat16* px = X_t + (size_t)p * C;
            for (int c = 0; c < c_per_g; c++) {
                double v = (double)__bfloat162float(__ldg(px + c));
                sum += v;
                sum_sq += v * v;
            }
        }
    }

    __shared__ double sm_sum[8][32];
    __shared__ double sm_sq[8][32];
    sm_sum[wid][g] = sum;
    sm_sq[wid][g] = sum_sq;
    __syncthreads();

    if (wid == 0) {
        double ts = 0.0, tq = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            ts += sm_sum[w][g];
            tq += sm_sq[w][g];
        }
        atomicAdd(&stats[(t * 32 + g) * 2 + 0], ts);
        atomicAdd(&stats[(t * 32 + g) * 2 + 1], tq);
    }
}

extern "C" __global__ void gn_nthwc_apply_g32_bf16(
    const __nv_bfloat16* __restrict__ X,
    const double* __restrict__ stats,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int T, int HW, int C, float eps, int apply_silu
) {
    int t = blockIdx.y;
    if (t >= T) return;

    int c_per_g = C >> 5;
    double inv_n = 1.0 / ((double)HW * (double)c_per_g);

    __shared__ float s_mean[32];
    __shared__ float s_inv_std[32];
    __shared__ float s_w[1024];
    __shared__ float s_b[1024];

    for (int g = threadIdx.x; g < 32; g += blockDim.x) {
        double m = stats[(t * 32 + g) * 2 + 0] * inv_n;
        double ms = stats[(t * 32 + g) * 2 + 1] * inv_n;
        double var = ms - m * m;
        if (var < 0.0) var = 0.0;
        s_mean[g] = (float)m;
        s_inv_std[g] = (float)(1.0 / sqrt(var + (double)eps));
    }
    for (int c = threadIdx.x; c < C && c < 1024; c += blockDim.x) {
        s_w[c] = __bfloat162float(weight[c]);
        s_b[c] = __bfloat162float(bias[c]);
    }
    __syncthreads();

    const __nv_bfloat16* X_t = X + (size_t)t * HW * C;
    __nv_bfloat16* Y_t = Y + (size_t)t * HW * C;

    if ((C & 3) == 0 && C <= 1024) {
        int c4_per_pix = C >> 2;
        size_t total_c4 = (size_t)HW * c4_per_pix;
        size_t stride = (size_t)gridDim.x * blockDim.x;
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total_c4; i += stride) {
            int c4 = (int)(i % c4_per_pix);
            int c = c4 << 2;
            int g = c / c_per_g;
            float m = s_mean[g];
            float is = s_inv_std[g];

            uint2 raw = __ldg(reinterpret_cast<const uint2*>(X_t + i * 4));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            float vals[4] = {f0.x, f0.y, f1.x, f1.y};
            #pragma unroll
            for (int v = 0; v < 4; v++) {
                float y = (vals[v] - m) * is * s_w[c + v] + s_b[c + v];
                if (apply_silu) {
                    y = y / (1.0f + expf(-y));
                }
                vals[v] = y;
            }
            uint2 out;
            __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&out);
            ob2[0] = __float22bfloat162_rn(make_float2(vals[0], vals[1]));
            ob2[1] = __float22bfloat162_rn(make_float2(vals[2], vals[3]));
            *reinterpret_cast<uint2*>(Y_t + i * 4) = out;
        }
    } else {
        size_t total = (size_t)HW * C;
        size_t stride = (size_t)gridDim.x * blockDim.x;
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
            int c = (int)(i % C);
            int g = c / c_per_g;
            float x = __bfloat162float(__ldg(X_t + i));
            float w = (c < 1024) ? s_w[c] : __bfloat162float(weight[c]);
            float b = (c < 1024) ? s_b[c] : __bfloat162float(bias[c]);
            float y = (x - s_mean[g]) * s_inv_std[g] * w + b;
            if (apply_silu) {
                y = y / (1.0f + expf(-y));
            }
            Y_t[i] = __float2bfloat16(y);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Winograd F(2x2, 3x3) 3D-Fused CausalConv3d on [T, H, W, C] (BF16)
//    Filter transform runs ONCE at model load time.
// ---------------------------------------------------------------------------

// w: [C_out, C_in, kt, 3, 3] -> U_3d: [16, kt * C_in, C_out]
extern "C" __global__ void wino_filter_3d_bf16(
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ U,
    int C_out, int C_in, int kt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C_out * C_in * kt;
    if (idx >= total) return;

    int k = idx % kt;
    int tmp = idx / kt;
    int ci = tmp % C_in;
    int co = tmp / C_in;

    const __nv_bfloat16* gp = w + (size_t)idx * 9;
    float g[3][3];
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            g[i][j] = __bfloat162float(gp[i * 3 + j]);

    float t[4][3];
    #pragma unroll
    for (int j = 0; j < 3; j++) {
        t[0][j] = g[0][j];
        t[1][j] = 0.5f * (g[0][j] + g[1][j] + g[2][j]);
        t[2][j] = 0.5f * (g[0][j] - g[1][j] + g[2][j]);
        t[3][j] = g[2][j];
    }

    size_t k_dim = (size_t)kt * C_in;
    size_t k_idx = (size_t)k * C_in + ci;
    size_t plane_stride = k_dim * C_out;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float u0 = t[i][0];
        float u1 = 0.5f * (t[i][0] + t[i][1] + t[i][2]);
        float u2 = 0.5f * (t[i][0] - t[i][1] + t[i][2]);
        float u3 = t[i][2];
        U[(size_t)(i * 4 + 0) * plane_stride + k_idx * C_out + co] = __float2bfloat16(u0);
        U[(size_t)(i * 4 + 1) * plane_stride + k_idx * C_out + co] = __float2bfloat16(u1);
        U[(size_t)(i * 4 + 2) * plane_stride + k_idx * C_out + co] = __float2bfloat16(u2);
        U[(size_t)(i * 4 + 3) * plane_stride + k_idx * C_out + co] = __float2bfloat16(u3);
    }
}

// Pre-summed temporal filter for causal frame 0 (to == 0):
// w: [C_out, C_in, kt, 3, 3] -> sum over k in FP32 -> U_sum: [16, C_in, C_out]
extern "C" __global__ void wino_filter_sum_bf16(
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ U_sum,
    int C_out, int C_in, int kt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C_out * C_in;
    if (idx >= total) return;

    int ci = idx % C_in;
    int co = idx / C_in;

    float g[3][3];
    #pragma unroll
    for (int i = 0; i < 3; i++)
        #pragma unroll
        for (int j = 0; j < 3; j++)
            g[i][j] = 0.0f;

    for (int k = 0; k < kt; k++) {
        const __nv_bfloat16* gp = w + ((size_t)idx * kt + k) * 9;
        #pragma unroll
        for (int i = 0; i < 3; i++)
            #pragma unroll
            for (int j = 0; j < 3; j++)
                g[i][j] += __bfloat162float(gp[i * 3 + j]);
    }

    float t[4][3];
    #pragma unroll
    for (int j = 0; j < 3; j++) {
        t[0][j] = g[0][j];
        t[1][j] = 0.5f * (g[0][j] + g[1][j] + g[2][j]);
        t[2][j] = 0.5f * (g[0][j] - g[1][j] + g[2][j]);
        t[3][j] = g[2][j];
    }

    size_t plane_stride = (size_t)C_in * C_out;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float u0 = t[i][0];
        float u1 = 0.5f * (t[i][0] + t[i][1] + t[i][2]);
        float u2 = 0.5f * (t[i][0] - t[i][1] + t[i][2]);
        float u3 = t[i][2];
        U_sum[(size_t)(i * 4 + 0) * plane_stride + (size_t)ci * C_out + co] = __float2bfloat16(u0);
        U_sum[(size_t)(i * 4 + 1) * plane_stride + (size_t)ci * C_out + co] = __float2bfloat16(u1);
        U_sum[(size_t)(i * 4 + 2) * plane_stride + (size_t)ci * C_out + co] = __float2bfloat16(u2);
        U_sum[(size_t)(i * 4 + 3) * plane_stride + (size_t)ci * C_out + co] = __float2bfloat16(u3);
    }
}

// Input transform for 1D tile chunk [tile_start, tile_start + strip_tiles) of output frame t_out_idx.
// Guarantees L2 residency even at wide resolutions (1920px / 3840px). Requires C_in % 4 == 0.
extern "C" __global__ void wino_input_3d_vec4_bf16(
    const __nv_bfloat16* __restrict__ X, // [T, H, W, C_in]
    __nv_bfloat16* __restrict__ V,       // [16, strip_tiles, kt_eff * C_in]
    int T, int H, int W, int C_in,
    int pad_t, int kt_eff, int t_out_idx,
    int tile_start, int strip_tiles, int W_tiles
) {
    int tile_local = blockIdx.x;
    int k = blockIdx.y;
    if (tile_local >= strip_tiles || k >= kt_eff) return;

    int tile_global = tile_start + tile_local;
    int ty = tile_global / W_tiles;
    int tx = tile_global - ty * W_tiles;

    int src_t;
    if (kt_eff > 1) {
        src_t = t_out_idx + k - pad_t;
        if (src_t < 0) src_t = 0;
        if (src_t >= T) src_t = T - 1;
    } else {
        src_t = t_out_idx;
        if (src_t >= T) src_t = T - 1;
    }

    int h0 = ty * 2 - 1;
    int w0 = tx * 2 - 1;
    const __nv_bfloat16* X_t = X + (size_t)src_t * H * W * C_in;
    size_t k_dim = (size_t)kt_eff * C_in;
    size_t plane_stride = (size_t)strip_tiles * k_dim;
    size_t v_base = (size_t)tile_local * k_dim + (size_t)k * C_in;

    int c4_count = C_in >> 2;
    for (int c4 = threadIdx.x; c4 < c4_count; c4 += blockDim.x) {
        int c = c4 << 2;
        float d[4][4][4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int hi = h0 + i;
            bool h_ok = (hi >= 0 && hi < H);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int wj = w0 + j;
                if (h_ok && wj >= 0 && wj < W) {
                    uint2 raw = __ldg(reinterpret_cast<const uint2*>(X_t + ((size_t)hi * W + wj) * C_in + c));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    float2 f0 = __bfloat1622float2(b2[0]);
                    float2 f1 = __bfloat1622float2(b2[1]);
                    d[i][j][0] = f0.x; d[i][j][1] = f0.y;
                    d[i][j][2] = f1.x; d[i][j][3] = f1.y;
                } else {
                    d[i][j][0] = 0.0f; d[i][j][1] = 0.0f;
                    d[i][j][2] = 0.0f; d[i][j][3] = 0.0f;
                }
            }
        }

        float t[4][4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int v = 0; v < 4; v++) {
                t[0][j][v] = d[0][j][v] - d[2][j][v];
                t[1][j][v] = d[1][j][v] + d[2][j][v];
                t[2][j][v] = d[2][j][v] - d[1][j][v];
                t[3][j][v] = d[1][j][v] - d[3][j][v];
            }
        }

        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint2 o0, o1, o2, o3;
            __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&o0);
            __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&o1);
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&o2);
            __nv_bfloat162* p3 = reinterpret_cast<__nv_bfloat162*>(&o3);
            p0[0] = __float22bfloat162_rn(make_float2(t[i][0][0] - t[i][2][0], t[i][0][1] - t[i][2][1]));
            p0[1] = __float22bfloat162_rn(make_float2(t[i][0][2] - t[i][2][2], t[i][0][3] - t[i][2][3]));
            p1[0] = __float22bfloat162_rn(make_float2(t[i][1][0] + t[i][2][0], t[i][1][1] + t[i][2][1]));
            p1[1] = __float22bfloat162_rn(make_float2(t[i][1][2] + t[i][2][2], t[i][1][3] + t[i][2][3]));
            p2[0] = __float22bfloat162_rn(make_float2(t[i][2][0] - t[i][1][0], t[i][2][1] - t[i][1][1]));
            p2[1] = __float22bfloat162_rn(make_float2(t[i][2][2] - t[i][1][2], t[i][2][3] - t[i][1][3]));
            p3[0] = __float22bfloat162_rn(make_float2(t[i][1][0] - t[i][3][0], t[i][1][1] - t[i][3][1]));
            p3[1] = __float22bfloat162_rn(make_float2(t[i][1][2] - t[i][3][2], t[i][1][3] - t[i][3][3]));
            *reinterpret_cast<uint2*>(V + (size_t)(i * 4 + 0) * plane_stride + v_base + c) = o0;
            *reinterpret_cast<uint2*>(V + (size_t)(i * 4 + 1) * plane_stride + v_base + c) = o1;
            *reinterpret_cast<uint2*>(V + (size_t)(i * 4 + 2) * plane_stride + v_base + c) = o2;
            *reinterpret_cast<uint2*>(V + (size_t)(i * 4 + 3) * plane_stride + v_base + c) = o3;
        }
    }
}

// Output transform + fused bias + optional fused residual add for 1D tile chunk.
// Requires C_out % 4 == 0.
extern "C" __global__ void wino_output_3d_vec4_bf16(
    const __nv_bfloat16* __restrict__ M,        // [16, strip_tiles, C_out]
    const __nv_bfloat16* __restrict__ bias,     // [C_out]
    const __nv_bfloat16* __restrict__ residual, // [T, H, W, C_out] (ignored when has_residual == 0)
    int has_residual,
    __nv_bfloat16* __restrict__ Y,              // [T, H, W, C_out]
    int H, int W, int C_out,
    int t_out_idx,
    int tile_start, int strip_tiles, int W_tiles
) {
    int tile_local = blockIdx.x;
    if (tile_local >= strip_tiles) return;

    int tile_global = tile_start + tile_local;
    int ty = tile_global / W_tiles;
    int tx = tile_global - ty * W_tiles;
    int h0 = ty * 2;
    int w0 = tx * 2;

    size_t plane_stride = (size_t)strip_tiles * C_out;
    size_t m_base = (size_t)tile_local * C_out;
    __nv_bfloat16* Y_t = Y + (size_t)t_out_idx * H * W * C_out;
    const __nv_bfloat16* R_t = has_residual ? (residual + (size_t)t_out_idx * H * W * C_out) : nullptr;

    int c4_count = C_out >> 2;
    for (int c4 = threadIdx.x; c4 < c4_count; c4 += blockDim.x) {
        int c = c4 << 2;
        uint2 braw = __ldg(reinterpret_cast<const uint2*>(bias + c));
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&braw);
        float2 bf0 = __bfloat1622float2(b2[0]), bf1 = __bfloat1622float2(b2[1]);
        float b[4] = {bf0.x, bf0.y, bf1.x, bf1.y};

        float m[4][4][4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                uint2 mraw = __ldg(reinterpret_cast<const uint2*>(M + (size_t)(i * 4 + j) * plane_stride + m_base + c));
                const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mraw);
                float2 f0 = __bfloat1622float2(m2[0]), f1 = __bfloat1622float2(m2[1]);
                m[i][j][0] = f0.x; m[i][j][1] = f0.y;
                m[i][j][2] = f1.x; m[i][j][3] = f1.y;
            }
        }

        float t[2][4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int v = 0; v < 4; v++) {
                t[0][j][v] = m[0][j][v] + m[1][j][v] + m[2][j][v];
                t[1][j][v] = m[1][j][v] - m[2][j][v] - m[3][j][v];
            }
        }

        #pragma unroll
        for (int i = 0; i < 2; i++) {
            int hi = h0 + i;
            if (hi < H) {
                if (w0 < W) {
                    size_t off = ((size_t)hi * W + w0) * C_out + c;
                    float r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (R_t) {
                        uint2 rr = __ldg(reinterpret_cast<const uint2*>(R_t + off));
                        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rr);
                        float2 f0 = __bfloat1622float2(r2[0]), f1 = __bfloat1622float2(r2[1]);
                        r[0] = f0.x; r[1] = f0.y; r[2] = f1.x; r[3] = f1.y;
                    }
                    uint2 out0;
                    __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&out0);
                    p0[0] = __float22bfloat162_rn(make_float2(
                        t[i][0][0] + t[i][1][0] + t[i][2][0] + b[0] + r[0],
                        t[i][0][1] + t[i][1][1] + t[i][2][1] + b[1] + r[1]));
                    p0[1] = __float22bfloat162_rn(make_float2(
                        t[i][0][2] + t[i][1][2] + t[i][2][2] + b[2] + r[2],
                        t[i][0][3] + t[i][1][3] + t[i][2][3] + b[3] + r[3]));
                    *reinterpret_cast<uint2*>(Y_t + off) = out0;
                }
                if (w0 + 1 < W) {
                    size_t off = ((size_t)hi * W + (w0 + 1)) * C_out + c;
                    float r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (R_t) {
                        uint2 rr = __ldg(reinterpret_cast<const uint2*>(R_t + off));
                        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rr);
                        float2 f0 = __bfloat1622float2(r2[0]), f1 = __bfloat1622float2(r2[1]);
                        r[0] = f0.x; r[1] = f0.y; r[2] = f1.x; r[3] = f1.y;
                    }
                    uint2 out1;
                    __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&out1);
                    p1[0] = __float22bfloat162_rn(make_float2(
                        t[i][1][0] - t[i][2][0] - t[i][3][0] + b[0] + r[0],
                        t[i][1][1] - t[i][2][1] - t[i][3][1] + b[1] + r[1]));
                    p1[1] = __float22bfloat162_rn(make_float2(
                        t[i][1][2] - t[i][2][2] - t[i][3][2] + b[2] + r[2],
                        t[i][1][3] - t[i][2][3] - t[i][3][3] + b[3] + r[3]));
                    *reinterpret_cast<uint2*>(Y_t + off) = out1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. General Strip-Chunked Causal 3D Im2Col on [T, H, W, C_in] (BF16)
//    Handles strided downsamplers (asymmetric pad), C_in=3 (conv_in), C_out=3 (conv_out).
//    Output col: [strip_h * W_out, kt_eff * kh * kw * C_in]
// ---------------------------------------------------------------------------

extern "C" __global__ void im2col_causal3d_nthwc_bf16(
    const __nv_bfloat16* __restrict__ X, // [T, H, W, C_in]
    __nv_bfloat16* __restrict__ col,     // [strip_h * W_out, kt_eff * kh * kw * C_in]
    int T, int H, int W, int C_in,
    int pad_t, int kt_eff, int kh, int kw,
    int stride_t, int stride_h, int stride_w,
    int pad_h_top, int pad_w_left,
    int t_out_idx,
    int ho_start, int strip_h, int W_out
) {
    int k_dim = kt_eff * kh * kw * C_in;
    size_t total = (size_t)strip_h * W_out * k_dim;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    int t_start = t_out_idx * stride_t;

    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int col_k = (int)(idx % k_dim);
        size_t pix = idx / k_dim;
        int wo = (int)(pix % W_out);
        int ho = ho_start + (int)(pix / W_out);

        int ci = col_k % C_in;
        int tmp = col_k / C_in;
        int s = tmp % kw; tmp /= kw;
        int r = tmp % kh; tmp /= kh;
        int k = tmp;

        int src_t;
        if (kt_eff > 1) {
            src_t = t_start + k - pad_t;
            if (src_t < 0) src_t = 0;
            if (src_t >= T) src_t = T - 1;
        } else {
            src_t = t_start;
            if (src_t >= T) src_t = T - 1;
        }

        int hi = ho * stride_h + r - pad_h_top;
        int wi = wo * stride_w + s - pad_w_left;

        if (hi >= 0 && hi < H && wi >= 0 && wi < W) {
            col[idx] = __ldg(X + ((((size_t)src_t * H + hi) * W + wi) * C_in) + ci);
        } else {
            col[idx] = __float2bfloat16(0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Fused Bias (+ Optional Residual) Add on [total_pixels, C] (BF16)
//    Supports in-place (dst == src).
// ---------------------------------------------------------------------------

extern "C" __global__ void add_bias_residual_nthwc_bf16(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    int has_residual,
    __nv_bfloat16* __restrict__ dst,
    size_t total_pixels,
    int C
) {
    if ((C & 3) == 0) {
        int c4 = C >> 2;
        size_t total_c4 = total_pixels * (size_t)c4;
        size_t stride = (size_t)gridDim.x * blockDim.x;
        for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_c4; idx += stride) {
            int c = (int)(idx % (size_t)c4) << 2;
            uint2 sraw = *reinterpret_cast<const uint2*>(src + idx * 4);
            uint2 braw = __ldg(reinterpret_cast<const uint2*>(bias + c));
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sraw);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&braw);
            float2 sf0 = __bfloat1622float2(s2[0]), sf1 = __bfloat1622float2(s2[1]);
            float2 bf0 = __bfloat1622float2(b2[0]), bf1 = __bfloat1622float2(b2[1]);
            float y0 = sf0.x + bf0.x, y1 = sf0.y + bf0.y, y2 = sf1.x + bf1.x, y3 = sf1.y + bf1.y;
            if (has_residual) {
                uint2 rraw = __ldg(reinterpret_cast<const uint2*>(residual + idx * 4));
                const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rraw);
                float2 rf0 = __bfloat1622float2(r2[0]), rf1 = __bfloat1622float2(r2[1]);
                y0 += rf0.x; y1 += rf0.y; y2 += rf1.x; y3 += rf1.y;
            }
            uint2 out;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
            o2[0] = __float22bfloat162_rn(make_float2(y0, y1));
            o2[1] = __float22bfloat162_rn(make_float2(y2, y3));
            *reinterpret_cast<uint2*>(dst + idx * 4) = out;
        }
    } else {
        size_t total = total_pixels * (size_t)C;
        size_t stride = (size_t)gridDim.x * blockDim.x;
        for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
            int c = (int)(idx % (size_t)C);
            float y = __bfloat162float(src[idx]) + __bfloat162float(__ldg(bias + c));
            if (has_residual) {
                y += __bfloat162float(__ldg(residual + idx));
            }
            dst[idx] = __float2bfloat16(y);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. 3D Pixel-Shuffle + Fused Bias + Official `remove_head(times=1)` on [T, H, W, C] (BF16)
//    Matches:
//      temporal=1: rearrange(x, "b (x y z c) f h w -> b c (f z) (h x) (w y)") then drop frame 1
//      temporal=0: rearrange(x, "b (x y c) f h w -> b c f (h x) (w y)")
// ---------------------------------------------------------------------------

extern "C" __global__ void pixel_shuffle_3d_nthwc_bf16(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias, // [C_in] fused from upscale_conv!
    __nv_bfloat16* __restrict__ dst,
    int T_in, int H_in, int W_in, int C_out,
    int temporal_upsample,
    int remove_head
) {
    int T_out = temporal_upsample
        ? (remove_head ? ((T_in * 2 > 2) ? (T_in * 2 - 1) : 1) : (T_in * 2))
        : T_in;
    int H_out = H_in * 2;
    int W_out = W_in * 2;
    int C_in = temporal_upsample ? (8 * C_out) : (4 * C_out);

    if ((C_out & 3) == 0) {
        int c4_out = C_out >> 2;
        size_t total_c4 = (size_t)T_out * H_out * W_out * c4_out;
        size_t stride = (size_t)gridDim.x * blockDim.x;
        for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_c4; idx += stride) {
            size_t tmp = idx;
            int c4 = (int)(tmp % c4_out); tmp /= c4_out;
            int wo = (int)(tmp % W_out); tmp /= W_out;
            int ho = (int)(tmp % H_out); tmp /= H_out;
            int to = (int)tmp;

            int hi = ho >> 1; int dx = ho & 1;
            int wi = wo >> 1; int dy = wo & 1;
            int ti, in_ch;
            if (temporal_upsample) {
                int t_full = remove_head ? ((to == 0) ? 0 : (to + 1)) : to;
                ti = t_full >> 1;
                int dz = t_full & 1;
                in_ch = (((dx * 2 + dy) * 2 + dz) * C_out) + (c4 << 2);
            } else {
                ti = to;
                in_ch = ((dx * 2 + dy) * C_out) + (c4 << 2);
            }
            size_t src_off = ((((size_t)ti * H_in + hi) * W_in + wi) * C_in) + in_ch;
            uint2 sraw = __ldg(reinterpret_cast<const uint2*>(src + src_off));
            uint2 braw = __ldg(reinterpret_cast<const uint2*>(bias + in_ch));
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sraw);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&braw);
            float2 sf0 = __bfloat1622float2(s2[0]), sf1 = __bfloat1622float2(s2[1]);
            float2 bf0 = __bfloat1622float2(b2[0]), bf1 = __bfloat1622float2(b2[1]);
            uint2 out;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
            o2[0] = __float22bfloat162_rn(make_float2(sf0.x + bf0.x, sf0.y + bf0.y));
            o2[1] = __float22bfloat162_rn(make_float2(sf1.x + bf1.x, sf1.y + bf1.y));
            *reinterpret_cast<uint2*>(dst + idx * 4) = out;
        }
    } else {
        size_t total = (size_t)T_out * H_out * W_out * C_out;
        size_t stride = (size_t)gridDim.x * blockDim.x;
        for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
            size_t tmp = idx;
            int c = (int)(tmp % C_out); tmp /= C_out;
            int wo = (int)(tmp % W_out); tmp /= W_out;
            int ho = (int)(tmp % H_out); tmp /= H_out;
            int to = (int)tmp;

            int hi = ho >> 1; int dx = ho & 1;
            int wi = wo >> 1; int dy = wo & 1;
            int ti, in_ch;
            if (temporal_upsample) {
                int t_full = remove_head ? ((to == 0) ? 0 : (to + 1)) : to;
                ti = t_full >> 1;
                int dz = t_full & 1;
                in_ch = (((dx * 2 + dy) * 2 + dz) * C_out) + c;
            } else {
                ti = to;
                in_ch = ((dx * 2 + dy) * C_out) + c;
            }
            size_t src_off = ((((size_t)ti * H_in + hi) * W_in + wi) * C_in) + in_ch;
            float y = __bfloat162float(__ldg(src + src_off)) + __bfloat162float(__ldg(bias + in_ch));
            dst[idx] = __float2bfloat16(y);
        }
    }
}
