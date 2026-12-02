#pragma once

#include "aquant.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__device__ __constant__ static const float AQ_DEV_SUB16[16] = {
    1.0f/16.0f,  2.0f/16.0f,  3.0f/16.0f,  4.0f/16.0f,
    5.0f/16.0f,  6.0f/16.0f,  7.0f/16.0f,  8.0f/16.0f,
    9.0f/16.0f,  10.0f/16.0f, 11.0f/16.0f, 12.0f/16.0f,
    13.0f/16.0f, 14.0f/16.0f, 15.0f/16.0f, 16.0f/16.0f,
};
__device__ __constant__ static const float AQ_DEV_BOOK_N1[2] = { -1.0f, 1.0f };
__device__ __constant__ static const float AQ_DEV_BOOK_N2[4] = { -1.0f, -2.0f/7.0f, 2.0f/7.0f, 1.0f };
__device__ __constant__ static const float AQ_DEV_BOOK_N3[8] = {
    -1.0f, -0.625f, -0.34375f, -0.109375f, 0.109375f, 0.34375f, 0.625f, 1.0f
};
__device__ __constant__ static const float AQ_DEV_BOOK_N4[16] = {
    -1.000f, -0.787f, -0.630f, -0.504f, -0.394f, -0.291f, -0.197f, -0.094f,
     0.094f,  0.197f,  0.291f,  0.394f,  0.504f,  0.630f,  0.787f,  1.000f
};

__device__ __forceinline__ float aq_dev_decode_elem(int t, const uint8_t * raw, int i) {
    uint16_t d16 = (uint16_t)raw[0] | ((uint16_t)raw[1] << 8);
    half dh;
    memcpy(&dh, &d16, 2);
    float d = __half2float(dh);

    if (t == AQ_TYPE_AQ2S8) {
        uint16_t dm16 = (uint16_t)raw[2] | ((uint16_t)raw[3] << 8);
        half dmh;
        memcpy(&dmh, &dm16, 2);
        float dmin = __half2float(dmh);
        int g = i >> 4;
        uint8_t scq = (raw[4 + (g >> 1)] >> ((g & 1) * 4)) & 0x0Fu;
        uint8_t mnq = (raw[8 + (g >> 1)] >> ((g & 1) * 4)) & 0x0Fu;
        int c = (raw[12 + (i >> 2)] >> ((i & 3) * 2)) & 3;
        return d * AQ_DEV_SUB16[scq] * (float)c - dmin * ((float)mnq * (1.0f / 15.0f));
    }

    int gsize = (t == AQ_TYPE_AQ3S8 || t == AQ_TYPE_AQ4S8) ? 8 : 16;
    int qk    = (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) ? 32 : 128;
    int ng    = qk / gsize;
    const uint8_t * sub = raw + 2;
    const uint8_t * qs  = sub + ((ng + 1) / 2);

    int g = i / gsize;
    uint8_t sq = (sub[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
    float eff = d * AQ_DEV_SUB16[sq];

    if (t == AQ_TYPE_AQ1) {
        uint16_t m16 = (uint16_t)raw[2] | ((uint16_t)raw[3] << 8);
        half mh;
        memcpy(&mh, &m16, 2);
        float m = __half2float(mh);
        const uint8_t * sub1 = raw + 4;
        const uint8_t * qs1  = raw + 8;
        int g1 = i >> 4;
        uint8_t sq1 = (sub1[g1 >> 1] >> ((g1 & 1) * 4)) & 0x0Fu;
        return m + (d * AQ_DEV_SUB16[sq1]) * AQ_DEV_BOOK_N1[(qs1[i >> 3] >> (i & 7)) & 1];
    } else if (t == AQ_TYPE_AQ2 || t == AQ_TYPE_AQ2S8) {
        return eff * AQ_DEV_BOOK_N2[(qs[i >> 2] >> ((i & 3) * 2)) & 3];
    } else if (t == AQ_TYPE_AQ3 || t == AQ_TYPE_AQ3S8) {
        int lo = (qs[i >> 2] >> ((i & 3) * 2)) & 3;
        int b2 = (qs[32 + (i >> 3)] >> (i & 7)) & 1;
        return eff * AQ_DEV_BOOK_N3[lo | (b2 << 2)];
    } else if (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) {
        return eff * AQ_DEV_BOOK_N4[(qs[i >> 1] >> ((i & 1) * 4)) & 15];
    } else {
        int lo = (qs[i >> 1] >> ((i & 1) * 4)) & 15;
        int b4 = (qs[64 + (i >> 3)] >> (i & 7)) & 1;
        return eff * ((2.0f * (float)(lo | (b4 << 4)) - 31.0f) / 31.0f);
    }
}

__device__ __forceinline__ float aq_dev_decode_fwht128_elem(int base_t, const uint8_t * raw, int i) {
    float acc = 0.0f;
    for (int j = 0; j < 128; ++j) {
        float sgn = (__popc(i & j) & 1) ? -1.0f : 1.0f;
        acc += sgn * aq_dev_decode_elem(base_t, raw, j);
    }
    return acc * 0.08838834764831844f;
}

__device__ __forceinline__ int aq_dev_tcq_coset(int state, int b0) {
    return ((state & 1) << 1) | (((state >> 1) ^ (state >> 2) ^ b0) & 1);
}

__device__ __forceinline__ float aq_dev_decode_aq2t_elem(const uint8_t * raw, int target_i) {
    uint16_t d16 = (uint16_t)raw[0] | ((uint16_t)raw[1] << 8);
    half dh; memcpy(&dh, &d16, 2);
    float d0 = __half2float(dh);
    const uint8_t * sub = raw + 2;
    const uint8_t * qs  = raw + 6;
    float acc = 0.0f;
    int st = 0;
    for (int j = 0; j < 128; ++j) {
        uint8_t sq = (sub[(j >> 4) >> 1] >> (((j >> 4) & 1) * 4)) & 0x0Fu;
        int code = (qs[j >> 2] >> ((j & 3) * 2)) & 3;
        int b0 = code & 1;
        int coset = aq_dev_tcq_coset(st, b0);
        float wrot = (d0 * AQ_DEV_SUB16[sq]) * AQ_DEV_BOOK_N3[coset + (code >> 1) * 4];
        st = ((st << 1) | b0) & 7;
        float sgn = (__popc(target_i & j) & 1) ? -1.0f : 1.0f;
        acc += sgn * wrot;
    }
    return acc * 0.08838834764831844f;
}

__device__ __forceinline__ float aq_dev_decode_any(int t, const uint8_t * raw, int i) {
    if (t == AQ_TYPE_AQ2H)   return aq_dev_decode_fwht128_elem(AQ_TYPE_AQ2, raw, i);
    if (t == AQ_TYPE_AQ2S8H) return aq_dev_decode_fwht128_elem(AQ_TYPE_AQ2S8, raw, i);
    if (t == AQ_TYPE_AQ2T)   return aq_dev_decode_aq2t_elem(raw, i);
    return aq_dev_decode_elem(t, raw, i);
}

__global__ static void k_aq_dequantize(int t, const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t k) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k) return;
    int qk = (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) ? 32 : 128;
    size_t ts = (t == AQ_TYPE_AQ1) ? 24 : (t == AQ_TYPE_AQ2) ? 38 : (t == AQ_TYPE_AQ2S8 || t == AQ_TYPE_AQ2S8H) ? 44 : (t == AQ_TYPE_AQ2H || t == AQ_TYPE_AQ2T) ? 38 :
                (t == AQ_TYPE_AQ3) ? 54 : (t == AQ_TYPE_AQ3S8) ? 58 : (t == AQ_TYPE_AQ4) ? 19 :
                (t == AQ_TYPE_AQ4S8) ? 20 : 86;
    int64_t b = idx / qk;
    int i = (int)(idx % qk);
    dst[idx] = aq_dev_decode_any(t, src + b * ts, i);
}

// One warp (32 threads) per output row for fast GEMV (y = W * x)
__global__ static void k_aq_gemv_f32(int t, const uint8_t * __restrict__ w, const float * __restrict__ x,
                                     float * __restrict__ y, int nrows, int ncols) {
    int row = blockIdx.x;
    if (row >= nrows) return;
    int qk = (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) ? 32 : 128;
    size_t ts = (t == AQ_TYPE_AQ1) ? 24 : (t == AQ_TYPE_AQ2) ? 38 : (t == AQ_TYPE_AQ2S8 || t == AQ_TYPE_AQ2S8H) ? 44 : (t == AQ_TYPE_AQ2H || t == AQ_TYPE_AQ2T) ? 38 :
                (t == AQ_TYPE_AQ3) ? 54 : (t == AQ_TYPE_AQ3S8) ? 58 : (t == AQ_TYPE_AQ4) ? 19 :
                (t == AQ_TYPE_AQ4S8) ? 20 : 86;
    int nb = ncols / qk;
    const uint8_t * row_ptr = w + (size_t)row * (size_t)nb * ts;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row_ptr + (size_t)b * ts;
        for (int i = threadIdx.x; i < qk; i += blockDim.x) {
            sum += aq_dev_decode_any(t, blk, i) * x[b * qk + i];
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }
    if (threadIdx.x == 0) y[row] = sum;
}

// -----------------------------------------------------------------------------
// CUDA Quantizer (1 thread per AQuant block -> massive parallelism on GPU)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float aq_dev_book_val(int t, int c) {
    if (t == AQ_TYPE_AQ1)   return AQ_DEV_BOOK_N1[c & 1];
    if (t == AQ_TYPE_AQ2)   return AQ_DEV_BOOK_N2[c & 3];
    if (t == AQ_TYPE_AQ3 || t == AQ_TYPE_AQ3S8) return AQ_DEV_BOOK_N3[c & 7];
    if (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) return AQ_DEV_BOOK_N4[c & 15];
    return (2.0f * (float)(c & 31) - 31.0f) / 31.0f;
}

__device__ __forceinline__ int aq_dev_encode_val(int t, float v) {
    if (t == AQ_TYPE_AQ1) return (v >= 0.0f) ? 1 : 0;
    if (t == AQ_TYPE_AQ5) {
        int c = (int)lrintf((v * 31.0f + 31.0f) * 0.5f);
        return c < 0 ? 0 : (c > 31 ? 31 : c);
    }
    const float * book = (t == AQ_TYPE_AQ2) ? AQ_DEV_BOOK_N2 :
                         (t == AQ_TYPE_AQ3 || t == AQ_TYPE_AQ3S8) ? AQ_DEV_BOOK_N3 : AQ_DEV_BOOK_N4;
    int n = (t == AQ_TYPE_AQ2) ? 4 : (t == AQ_TYPE_AQ3 || t == AQ_TYPE_AQ3S8) ? 8 : 16;
    int best = 0;
    float bd = fabsf(v - book[0]);
    for (int i = 1; i < n; ++i) {
        float d = fabsf(v - book[i]);
        if (d < bd) { bd = d; best = i; }
    }
    return best;
}

__device__ __forceinline__ uint16_t aq_dev_f32_to_f16_bits(float v) {
    __half h = __float2half(v);
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

__device__ __forceinline__ float aq_dev_f16_bits_to_f32(uint16_t u) {
    __half h;
    memcpy(&h, &u, 2);
    return __half2float(h);
}

__global__ static void k_aq_quantize_aq1(const float * __restrict__ x, uint8_t * __restrict__ dst,
                                         int64_t nb, const float * __restrict__ imatrix, int64_t row_k) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float * xb = x + b * 128;
    const float * wb = imatrix ? (imatrix + ((b * 128) % row_k)) : nullptr;
    block_aq1 * out = (block_aq1 *)(dst + (size_t)b * sizeof(block_aq1));

    float sw = 0.0f, sx = 0.0f;
    for (int i = 0; i < 128; ++i) {
        float imp = wb ? wb[i] : 1.0f;
        sw += imp;
        sx += imp * xb[i];
    }
    float m = (sw > 1e-12f) ? (sx / sw) : 0.0f;

    float opt_scale[8];
    int codes[128];
    for (int it = 0; it < 2; ++it) {
        for (int g = 0; g < 8; ++g) {
            float num = 0.0f, den = 0.0f;
            for (int j = 0; j < 16; ++j) {
                int idx = g * 16 + j;
                float imp = wb ? wb[idx] : 1.0f;
                float r = xb[idx] - m;
                int c = (r >= 0.0f) ? 1 : 0;
                codes[idx] = c;
                num += imp * r * (c ? 1.0f : -1.0f);
                den += imp;
            }
            opt_scale[g] = (den > 1e-12f && num > 0.0f) ? (num / den) : 0.0f;
        }
        float res_num = 0.0f;
        for (int g = 0; g < 8; ++g) {
            for (int j = 0; j < 16; ++j) {
                int idx = g * 16 + j;
                float imp = wb ? wb[idx] : 1.0f;
                res_num += imp * (xb[idx] - opt_scale[g] * (codes[idx] ? 1.0f : -1.0f));
            }
        }
        m = (sw > 1e-12f) ? (res_num / sw) : m;
    }

    float d = 0.0f;
    for (int g = 0; g < 8; ++g) if (opt_scale[g] > d) d = opt_scale[g];
    uint16_t d16 = aq_dev_f32_to_f16_bits(d);
    uint16_t m16 = aq_dev_f32_to_f16_bits(m);
    float df = aq_dev_f16_bits_to_f32(d16);
    float mf = aq_dev_f16_bits_to_f32(m16);

    uint8_t sq[8];
    for (int g = 0; g < 8; ++g) {
        int best_q = (df > 0.0f) ? ((int)lrintf((opt_scale[g] / df) * 16.0f) - 1) : 0;
        if (best_q < 0) best_q = 0; if (best_q > 15) best_q = 15;
        int qlo = (best_q > 0) ? best_q - 1 : 0;
        int qhi = (best_q < 15) ? best_q + 1 : 15;
        float best_gerr = 1e30f;
        int chosen_q = best_q;
        for (int q = qlo; q <= qhi; ++q) {
            float e = df * AQ_DEV_SUB16[q];
            float gerr = 0.0f;
            for (int j = 0; j < 16; ++j) {
                int idx = g * 16 + j;
                float r = xb[idx] - mf;
                int c = (r >= 0.0f) ? 1 : 0;
                float diff = r - e * (c ? 1.0f : -1.0f);
                float imp = wb ? wb[idx] : 1.0f;
                gerr += imp * diff * diff;
            }
            if (gerr < best_gerr) { best_gerr = gerr; chosen_q = q; }
        }
        sq[g] = (uint8_t)chosen_q;
        for (int j = 0; j < 16; ++j) {
            int idx = g * 16 + j;
            codes[idx] = ((xb[idx] - mf) >= 0.0f) ? 1 : 0;
        }
    }

    out->d = d16;
    out->m = m16;
    for (int g = 0; g < 4; ++g) out->sub[g] = (uint8_t)(sq[2*g] | (sq[2*g+1] << 4));
    for (int i = 0; i < 16; ++i) out->qs[i] = 0;
    for (int i = 0; i < 128; ++i) if (codes[i]) out->qs[i >> 3] |= (uint8_t)(1u << (i & 7));
}

__global__ static void k_aq_quantize_aq2s8(const float * __restrict__ x, uint8_t * __restrict__ dst,
                                           int64_t nb, const float * __restrict__ imatrix, int64_t row_k) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float * xb = x + b * 128;
    const float * wb = imatrix ? (imatrix + ((b * 128) % row_k)) : nullptr;
    block_aq2s8 * out = (block_aq2s8 *)(dst + (size_t)b * sizeof(block_aq2s8));

    float gmin[8], gmax[8];
    for (int g = 0; g < 8; ++g) {
        float lo = xb[g * 16], hi = lo;
        for (int j = 1; j < 16; ++j) {
            float v = xb[g * 16 + j];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        gmin[g] = lo; gmax[g] = hi;
    }

    const float CLIPS[3] = { 1.0f, 0.88f, 0.76f };
    float best_err = 1e30f;
    uint16_t best_d16 = 0, best_dm16 = 0;
    uint8_t best_sc[8] = {0}, best_mn[8] = {0};
    uint8_t best_qs[32] = {0};

    for (int ci = 0; ci < 3; ++ci) {
        float clip = CLIPS[ci];
        float opt_sc[8], opt_mn[8];
        for (int g = 0; g < 8; ++g) {
            float mid = 0.5f * (gmin[g] + gmax[g]);
            float hr = 0.5f * (gmax[g] - gmin[g]) * clip;
            float lo = mid - hr, hi = mid + hr;
            float sc = (hi - lo) / 3.0f;
            float mn = -lo;
            if (mn < 0.0f) { mn = 0.0f; sc = (hi > 0.0f) ? (hi / 3.0f) : 0.0f; }
            if (sc < 1e-12f) sc = 1e-12f;

            for (int it = 0; it < 2; ++it) {
                float sw = 0.0f, sq = 0.0f, sqq = 0.0f, sx = 0.0f, sqx = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    int idx = g * 16 + j;
                    float w = xb[idx];
                    float imp = wb ? wb[idx] : 1.0f;
                    int c = (int)lrintf((w + mn) / sc);
                    if (c < 0) c = 0; if (c > 3) c = 3;
                    sw += imp; sq += imp * (float)c; sqq += imp * (float)(c * c);
                    sx += imp * w; sqx += imp * (float)c * w;
                }
                float det = sqq * sw - sq * sq;
                if (det > 1e-12f) {
                    float sc_n = (sqx * sw - sq * sx) / det;
                    float mn_n = -(sqq * sx - sq * sqx) / det;
                    if (sc_n > 1e-12f && mn_n >= 0.0f) { sc = sc_n; mn = mn_n; }
                    else if (sc_n > 1e-12f && mn_n < 0.0f) { mn = 0.0f; sc = (sqq > 1e-12f && sqx > 0.0f) ? (sqx / sqq) : sc; }
                }
            }
            opt_sc[g] = sc; opt_mn[g] = mn;
        }

        float d = 0.0f, dmin = 0.0f;
        for (int g = 0; g < 8; ++g) {
            if (opt_sc[g] > d) d = opt_sc[g];
            if (opt_mn[g] > dmin) dmin = opt_mn[g];
        }
        uint16_t d16 = aq_dev_f32_to_f16_bits(d);
        uint16_t dm16 = aq_dev_f32_to_f16_bits(dmin);
        float df = aq_dev_f16_bits_to_f32(d16);
        float dmf = aq_dev_f16_bits_to_f32(dm16);

        uint8_t scq[8], mnq[8];
        uint8_t qs_tmp[32] = {0};
        float err = 0.0f;
        for (int g = 0; g < 8; ++g) {
            int sq0 = (df > 0.0f) ? ((int)lrintf((opt_sc[g] / df) * 16.0f) - 1) : 0;
            int mq0 = (dmf > 0.0f) ? (int)lrintf((opt_mn[g] / dmf) * 15.0f) : 0;
            if (sq0 < 0) sq0 = 0; if (sq0 > 15) sq0 = 15;
            if (mq0 < 0) mq0 = 0; if (mq0 > 15) mq0 = 15;
            int slo = (sq0 > 0) ? sq0 - 1 : 0, shi = (sq0 < 15) ? sq0 + 1 : 15;
            int mlo = (mq0 > 0) ? mq0 - 1 : 0, mhi = (mq0 < 15) ? mq0 + 1 : 15;
            float best_gerr = 1e30f;
            int bsq = sq0, bmq = mq0;
            for (int sqi = slo; sqi <= shi; ++sqi) {
                float es = df * AQ_DEV_SUB16[sqi];
                for (int mqi = mlo; mqi <= mhi; ++mqi) {
                    float em = dmf * ((float)mqi * (1.0f / 15.0f));
                    float gerr = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        int idx = g * 16 + j;
                        float w = xb[idx];
                        float imp = wb ? wb[idx] : 1.0f;
                        int c = (es > 0.0f) ? (int)lrintf((w + em) / es) : 0;
                        if (c < 0) c = 0; if (c > 3) c = 3;
                        float diff = w - (es * (float)c - em);
                        gerr += imp * diff * diff;
                    }
                    if (gerr < best_gerr) { best_gerr = gerr; bsq = sqi; bmq = mqi; }
                }
            }
            scq[g] = (uint8_t)bsq; mnq[g] = (uint8_t)bmq;
            float es = df * AQ_DEV_SUB16[bsq];
            float em = dmf * ((float)bmq * (1.0f / 15.0f));
            for (int j = 0; j < 16; ++j) {
                int idx = g * 16 + j;
                int c = (es > 0.0f) ? (int)lrintf((xb[idx] + em) / es) : 0;
                if (c < 0) c = 0; if (c > 3) c = 3;
                qs_tmp[idx >> 2] |= (uint8_t)(c << ((idx & 3) * 2));
            }
            err += best_gerr;
        }
        if (err < best_err) {
            best_err = err; best_d16 = d16; best_dm16 = dm16;
            for (int g = 0; g < 8; ++g) { best_sc[g] = scq[g]; best_mn[g] = mnq[g]; }
            for (int i = 0; i < 32; ++i) best_qs[i] = qs_tmp[i];
        }
    }

    out->d = best_d16;
    out->dmin = best_dm16;
    for (int g = 0; g < 4; ++g) {
        out->scales[g] = (uint8_t)(best_sc[2*g] | (best_sc[2*g+1] << 4));
        out->mins[g]   = (uint8_t)(best_mn[2*g] | (best_mn[2*g+1] << 4));
    }
    for (int i = 0; i < 32; ++i) out->qs[i] = best_qs[i];
}

__global__ static void k_aq_quantize_general(int t, const float * __restrict__ x, uint8_t * __restrict__ dst,
                                             int64_t nb, const float * __restrict__ imatrix, int64_t row_k) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    int qk = (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) ? 32 : 128;
    int gsize = (t == AQ_TYPE_AQ3S8 || t == AQ_TYPE_AQ4S8) ? 8 : 16;
    int ng = qk / gsize;
    size_t ts = (t == AQ_TYPE_AQ2) ? 38 : (t == AQ_TYPE_AQ3) ? 54 : (t == AQ_TYPE_AQ3S8) ? 58 :
                (t == AQ_TYPE_AQ4) ? 19 : (t == AQ_TYPE_AQ4S8) ? 20 : 86;

    const float * xb = x + b * qk;
    const float * wb = imatrix ? (imatrix + ((b * qk) % row_k)) : nullptr;
    uint8_t * raw = dst + (size_t)b * ts;
    uint8_t * sub = raw + 2;
    uint8_t * qs  = sub + ((ng + 1) / 2);

    float opt_scale[16];
    float d = 0.0f;
    for (int g = 0; g < ng; ++g) {
        float acc = 0.0f;
        for (int j = 0; j < gsize; ++j) {
            float a = fabsf(xb[g * gsize + j]);
            if (a > acc) acc = a;
        }
        opt_scale[g] = acc;
        if (acc > d) d = acc;
    }

    uint16_t d16 = aq_dev_f32_to_f16_bits(d);
    float df = aq_dev_f16_bits_to_f32(d16);
    uint8_t sq[16];
    float eff[16];
    for (int g = 0; g < ng; ++g) {
        int q = (df > 0.0f) ? ((int)ceilf((opt_scale[g] / df) * 16.0f) - 1) : 0;
        if (q < 0) q = 0; if (q > 15) q = 15;
        sq[g] = (uint8_t)q;
        eff[g] = df * AQ_DEV_SUB16[q];
    }

    int codes[128];
    for (int it = 0; it < 2; ++it) {
        for (int g = 0; g < ng; ++g) {
            float num = 0.0f, den = 0.0f, e = eff[g];
            for (int j = 0; j < gsize; ++j) {
                int idx = g * gsize + j;
                float w = xb[idx];
                float imp = wb ? wb[idx] : 1.0f;
                int c = aq_dev_encode_val(t, (e > 0.0f) ? (w / e) : 0.0f);
                codes[idx] = c;
                float qv = aq_dev_book_val(t, c);
                num += imp * w * qv;
                den += imp * qv * qv;
            }
            opt_scale[g] = (den > 1e-12f && num > 0.0f) ? (num / den) : opt_scale[g];
        }
        d = 0.0f;
        for (int g = 0; g < ng; ++g) if (opt_scale[g] > d) d = opt_scale[g];
        d16 = aq_dev_f32_to_f16_bits(d);
        df = aq_dev_f16_bits_to_f32(d16);
        for (int g = 0; g < ng; ++g) {
            int q = (df > 0.0f) ? ((int)lrintf((opt_scale[g] / df) * 16.0f) - 1) : 0;
            if (q < 0) q = 0; if (q > 15) q = 15;
            sq[g] = (uint8_t)q;
            eff[g] = df * AQ_DEV_SUB16[q];
        }
    }

    for (int g = 0; g < ng; ++g) {
        float e = eff[g];
        for (int j = 0; j < gsize; ++j) {
            int idx = g * gsize + j;
            codes[idx] = aq_dev_encode_val(t, (e > 0.0f) ? (xb[idx] / e) : 0.0f);
        }
    }

    raw[0] = (uint8_t)(d16 & 0xFFu);
    raw[1] = (uint8_t)((d16 >> 8) & 0xFFu);
    for (int g = 0; g < (ng + 1) / 2; ++g) sub[g] = 0;
    for (int g = 0; g < ng; ++g) sub[g >> 1] |= (uint8_t)(sq[g] << ((g & 1) * 4));

    if (t == AQ_TYPE_AQ2) {
        for (int i = 0; i < 32; ++i) qs[i] = 0;
        for (int i = 0; i < 128; ++i) qs[i >> 2] |= (uint8_t)((codes[i] & 3) << ((i & 3) * 2));
    } else if (t == AQ_TYPE_AQ3 || t == AQ_TYPE_AQ3S8) {
        for (int i = 0; i < 48; ++i) qs[i] = 0;
        uint8_t * hi = qs + 32;
        for (int i = 0; i < 128; ++i) {
            int c = codes[i];
            qs[i >> 2] |= (uint8_t)((c & 3) << ((i & 3) * 2));
            if (c & 4) hi[i >> 3] |= (uint8_t)(1u << (i & 7));
        }
    } else if (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) {
        for (int i = 0; i < 16; ++i) qs[i] = 0;
        for (int i = 0; i < 32; ++i) qs[i >> 1] |= (uint8_t)((codes[i] & 15) << ((i & 1) * 4));
    } else {
        for (int i = 0; i < 80; ++i) qs[i] = 0;
        uint8_t * hi = qs + 64;
        for (int i = 0; i < 128; ++i) {
            int c = codes[i];
            qs[i >> 1] |= (uint8_t)((c & 15) << ((i & 1) * 4));
            if (c & 16) hi[i >> 3] |= (uint8_t)(1u << (i & 7));
        }
    }
}

static inline void aq_quantize_cuda(enum aq_type t, const float * d_x, void * d_dst,
                                    int64_t total_elems, const float * d_imatrix,
                                    int64_t row_k, cudaStream_t stream) {
    int qk = (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) ? 32 : 128;
    int64_t nb = total_elems / qk;
    if (nb <= 0) return;
    int threads = 128;
    int blocks = (int)((nb + threads - 1) / threads);
    if (t == AQ_TYPE_AQ1) {
        k_aq_quantize_aq1<<<blocks, threads, 0, stream>>>(d_x, (uint8_t *)d_dst, nb, d_imatrix, row_k);
    } else if (t == AQ_TYPE_AQ2S8) {
        k_aq_quantize_aq2s8<<<blocks, threads, 0, stream>>>(d_x, (uint8_t *)d_dst, nb, d_imatrix, row_k);
    } else {
        k_aq_quantize_general<<<blocks, threads, 0, stream>>>((int)t, d_x, (uint8_t *)d_dst, nb, d_imatrix, row_k);
    }
}
