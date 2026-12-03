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
        return d * ((float)scq * (1.0f / 15.0f)) * (float)c - dmin * ((float)mnq * (1.0f / 15.0f));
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
    } else if (t == AQ_TYPE_AQ2) {
        return eff * AQ_DEV_BOOK_N2[(qs[i >> 2] >> ((i & 3) * 2)) & 3];

    } else if (t == AQ_TYPE_AQ3S8) {
        uint16_t dm16 = (uint16_t)raw[2] | ((uint16_t)raw[3] << 8);
        half dmh; memcpy(&dmh, &dm16, 2);
        float dm = __half2float(dmh);
        const uint8_t * scs = raw + 4;
        const uint8_t * mns = raw + 8;
        const uint8_t * qs3 = raw + 12;
        const uint8_t * hi3 = qs3 + 32;
        int g3 = i >> 4;
        uint8_t sq3 = (scs[g3 >> 1] >> ((g3 & 1) * 4)) & 0x0Fu;
        uint8_t mq3 = (mns[g3 >> 1] >> ((g3 & 1) * 4)) & 0x0Fu;
        float es = d  * ((float)sq3 * (1.0f / 15.0f));
        float em = dm * ((float)mq3 * (1.0f / 15.0f));
        int lo = (qs3[i >> 2] >> ((i & 3) * 2)) & 3;
        int b2 = (hi3[i >> 3] >> (i & 7)) & 1;
        return es * (float)(lo | (b2 << 2)) - em;
    } else if (t == AQ_TYPE_AQ3) {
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
                (t == AQ_TYPE_AQ3) ? 54 : (t == AQ_TYPE_AQ3S8) ? 60 : (t == AQ_TYPE_AQ4) ? 19 :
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
                (t == AQ_TYPE_AQ3) ? 54 : (t == AQ_TYPE_AQ3S8) ? 60 : (t == AQ_TYPE_AQ4) ? 19 :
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

__device__ static inline void aq_dev_fwht_128(float * x) {
    for (int len = 1; len < 128; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt128 = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) x[i] *= inv_sqrt128;
}

__device__ static inline float aq_dev_make_qp_quants(int n, int nmax, const float * x, uint8_t * L, const float * quant_weights) {
    float maxv = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (x[i] > maxv) maxv = x[i];
    }
    if (maxv == 0.0f) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.0f;
    }
    float iscale = (float)nmax / maxv;
    for (int i = 0; i < n; ++i) L[i] = (uint8_t)lrintf(iscale * x[i]);
    float scale = 1.0f / iscale;
    float best_mse = 0.0f;
    for (int i = 0; i < n; ++i) {
        float diff = x[i] - scale * (float)L[i];
        best_mse += quant_weights[i] * diff * diff;
    }
    for (int is = -4; is <= 4; ++is) {
        if (is == 0) continue;
        float iscale_is = (0.1f * (float)is + (float)nmax) / maxv;
        float sumlx = 0.0f, suml2 = 0.0f;
        for (int i = 0; i < n; ++i) {
            int l = (int)lrintf(iscale_is * x[i]);
            if (l > nmax) l = nmax;
            sumlx += quant_weights[i] * x[i] * (float)l;
            suml2 += quant_weights[i] * (float)(l * l);
        }
        if (suml2 > 0.0f) {
            float sc = sumlx / suml2;
            float mse = 0.0f;
            for (int i = 0; i < n; ++i) {
                int l = (int)lrintf(iscale_is * x[i]);
                if (l > nmax) l = nmax;
                float diff = x[i] - sc * (float)l;
                mse += quant_weights[i] * diff * diff;
            }
            if (mse < best_mse) {
                best_mse = mse;
                scale = sc;
                iscale = iscale_is;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        int l = (int)lrintf(iscale * x[i]);
        if (l < 0) l = 0;
        if (l > nmax) l = nmax;
        L[i] = (uint8_t)l;
    }
    return scale;
}

__device__ static inline float aq_dev_make_qkx3_quants(int n, int nmax, const float * x, const float * weights,
                                                       uint8_t * L, float * the_min, float rmin, float rdelta, int nstep) {
    float minv = x[0], maxv = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (minv > 0.0f) minv = 0.0f;
    if (maxv <= minv) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -minv;
        return 0.0f;
    }
    float iscale = (float)nmax / (maxv - minv);
    float scale = 1.0f / iscale;
    float best_mad = 0.0f;
    for (int i = 0; i < n; ++i) {
        int l = (int)lrintf(iscale * (x[i] - minv));
        if (l < 0) l = 0; if (l > nmax) l = nmax;
        L[i] = (uint8_t)l;
        float diff = scale * (float)l + minv - x[i];
        best_mad += weights[i] * diff * diff;
    }
    if (nstep < 1) {
        *the_min = -minv;
        return scale;
    }
    uint8_t Laux[16];
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * (float)is + (float)nmax) / (maxv - minv);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < n; ++i) {
            int l = (int)lrintf(iscale * (x[i] - minv));
            if (l < 0) l = 0; if (l > nmax) l = nmax;
            Laux[i] = (uint8_t)l;
            float w = weights[i];
            sum_l += w * (float)l;
            sum_l2 += w * (float)(l * l);
            sum_xl += w * (float)l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.0f) {
                this_min = 0.0f;
                this_scale = sum_xl / sum_l2;
            }
            float mad = 0.0f;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * (float)Laux[i] + this_min - x[i];
                mad += weights[i] * diff * diff;
            }
            if (mad < best_mad) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_mad = mad;
                scale = this_scale;
                minv = this_min;
            }
        }
    }
    *the_min = -minv;
    return scale;
}

__device__ static inline void aq_dev_quantize_qkx3_block(int nbits, const float * xb, const float * wb, uint8_t * raw) {
    const int nmax = (1 << nbits) - 1;
    float weights[128];
    {
        float sum2 = 0.0f;
        for (int i = 0; i < 128; ++i) sum2 += xb[i] * xb[i];
        float sigma2 = sum2 * (1.0f / 128.0f);
        for (int i = 0; i < 128; ++i) {
            float s = sqrtf(sigma2 + xb[i] * xb[i]) + 1e-12f;
            weights[i] = wb ? (wb[i] * s) : s;
        }
    }

    float scales[8], mins[8], sw[8];
    uint8_t L[128];
    for (int g = 0; g < 8; ++g) {
        float gw = 0.0f;
        for (int j = 0; j < 16; ++j) gw += weights[g * 16 + j];
        sw[g] = (gw > 0.0f) ? gw : 1.0f;
        scales[g] = aq_dev_make_qkx3_quants(16, nmax, xb + g * 16, weights + g * 16, L + g * 16, &mins[g], -0.9f, 0.05f, 36);
    }

    uint8_t scq[8], mnq[8];
    float dm_raw = aq_dev_make_qp_quants(8, 15, scales, scq, sw);
    float mm_raw = aq_dev_make_qp_quants(8, 15, mins,   mnq, sw);
    uint16_t d16  = aq_dev_f32_to_f16_bits(dm_raw * 15.0f);
    uint16_t dm16 = aq_dev_f32_to_f16_bits(mm_raw * 15.0f);
    float df  = aq_dev_f16_bits_to_f32(d16);
    float dmf = aq_dev_f16_bits_to_f32(dm16);

    uint8_t final_sc[8], final_mn[8];
    uint8_t final_qs[48];
    for (int i = 0; i < 48; ++i) final_qs[i] = 0;

    for (int g = 0; g < 8; ++g) {
        int sq0 = (int)scq[g];
        if (sq0 < 0) sq0 = 0; if (sq0 > 15) sq0 = 15;
        int mq0 = (int)mnq[g];
        if (mq0 < 0) mq0 = 0; if (mq0 > 15) mq0 = 15;
        int slo = (sq0 > 0) ? sq0 - 1 : 0, shi = (sq0 < 15) ? sq0 + 1 : 15;
        int mlo = (mq0 > 0) ? mq0 - 1 : 0, mhi = (mq0 < 15) ? mq0 + 1 : 15;
        float best_gerr = 1e30f;
        int bsq = sq0, bmq = mq0;
        for (int sqi = slo; sqi <= shi; ++sqi) {
            float es = df * ((float)sqi * (1.0f / 15.0f));
            for (int mqi = mlo; mqi <= mhi; ++mqi) {
                float em = dmf * ((float)mqi * (1.0f / 15.0f));
                float gerr = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    int idx = g * 16 + j;
                    float w = xb[idx];
                    int c = (es > 0.0f) ? (int)lrintf((w + em) / es) : 0;
                    if (c < 0) c = 0; if (c > nmax) c = nmax;
                    float diff = w - (es * (float)c - em);
                    gerr += weights[idx] * diff * diff;
                }
                if (gerr < best_gerr) { best_gerr = gerr; bsq = sqi; bmq = mqi; }
            }
        }
        final_sc[g] = (uint8_t)bsq;
        final_mn[g] = (uint8_t)bmq;
        float es = df * ((float)bsq * (1.0f / 15.0f));
        float em = dmf * ((float)bmq * (1.0f / 15.0f));
        for (int j = 0; j < 16; ++j) {
            int idx = g * 16 + j;
            int c = (es > 0.0f) ? (int)lrintf((xb[idx] + em) / es) : 0;
            if (c < 0) c = 0; if (c > nmax) c = nmax;
            final_qs[idx >> 2] |= (uint8_t)((c & 3) << ((idx & 3) * 2));
            if (nbits == 3 && (c & 4)) final_qs[32 + (idx >> 3)] |= (uint8_t)(1u << (idx & 7));
        }
    }

    raw[0] = (uint8_t)(d16 & 0xFFu); raw[1] = (uint8_t)((d16 >> 8) & 0xFFu);
    raw[2] = (uint8_t)(dm16 & 0xFFu); raw[3] = (uint8_t)((dm16 >> 8) & 0xFFu);
    for (int g = 0; g < 4; ++g) {
        raw[4 + g] = (uint8_t)(final_sc[2 * g] | (final_sc[2 * g + 1] << 4));
        raw[8 + g] = (uint8_t)(final_mn[2 * g] | (final_mn[2 * g + 1] << 4));
    }
    int qbytes = (nbits == 2) ? 32 : 48;
    for (int i = 0; i < qbytes; ++i) raw[12 + i] = final_qs[i];
}

__global__ static void k_aq_quantize_qkx3(int nbits, const float * __restrict__ x, uint8_t * __restrict__ dst,
                                          int64_t nb, const float * __restrict__ imatrix, int64_t row_k) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float * xb = x + b * 128;
    const float * wb = imatrix ? (imatrix + ((b * 128) % row_k)) : nullptr;
    size_t ts = (nbits == 2) ? sizeof(block_aq2s8) : sizeof(block_aq3s8);
    aq_dev_quantize_qkx3_block(nbits, xb, wb, dst + (size_t)b * ts);
}

__device__ static inline void aq_dev_quantize_general_block(int t, const float * xb, const float * wb, uint8_t * raw) {
    int qk = (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) ? 32 : 128;
    int gsize = (t == AQ_TYPE_AQ3S8 || t == AQ_TYPE_AQ4S8) ? 8 : 16;
    int ng = qk / gsize;
    uint8_t * sub = raw + 2;
    uint8_t * qs  = sub + ((ng + 1) / 2);

    float w_imp[128];
    {
        float sum2 = 0.0f;
        for (int i = 0; i < qk; ++i) sum2 += xb[i] * xb[i];
        float sigma2 = sum2 / (float)qk;
        for (int i = 0; i < qk; ++i) {
            float sw_i = sqrtf(sigma2 + xb[i] * xb[i]) + 1e-12f;
            w_imp[i] = wb ? (wb[i] * sw_i) : sw_i;
        }
    }

    float base_scale[16];
    for (int g = 0; g < ng; ++g) {
        float acc = 0.0f;
        for (int j = 0; j < gsize; ++j) {
            float a = fabsf(xb[g * gsize + j]);
            if (a > acc) acc = a;
        }
        base_scale[g] = acc;
    }

    const float CLIPS[3] = { 1.0f, 0.85f, 0.72f };
    int nclips = (t <= AQ_TYPE_AQ3S8) ? 3 : 2;
    float best_err = 1e30f;
    uint16_t best_d16 = 0;
    uint8_t best_sq[16] = {0};
    uint8_t best_codes[128];
    for (int i = 0; i < qk; ++i) best_codes[i] = 0;

    for (int ci = 0; ci < nclips; ++ci) {
        float clip = CLIPS[ci];
        float opt_scale[16];
        float d = 0.0f;
        for (int g = 0; g < ng; ++g) {
            opt_scale[g] = base_scale[g] * clip;
            if (opt_scale[g] > d) d = opt_scale[g];
        }
        uint16_t d16 = aq_dev_f32_to_f16_bits(d);
        float df = aq_dev_f16_bits_to_f32(d16);
        float eff[16];
        for (int g = 0; g < ng; ++g) {
            int q = (df > 0.0f) ? ((int)ceilf((opt_scale[g] / df) * 16.0f) - 1) : 0;
            if (q < 0) q = 0; if (q > 15) q = 15;
            eff[g] = df * AQ_DEV_SUB16[q];
        }

        uint8_t codes[128];
        for (int it = 0; it < 2; ++it) {
            for (int g = 0; g < ng; ++g) {
                float num = 0.0f, den = 0.0f, e = eff[g];
                for (int j = 0; j < gsize; ++j) {
                    int idx = g * gsize + j;
                    float w = xb[idx];
                    int c = aq_dev_encode_val(t, (e > 0.0f) ? (w / e) : 0.0f);
                    codes[idx] = (uint8_t)c;
                    float qv = aq_dev_book_val(t, c);
                    num += w_imp[idx] * w * qv;
                    den += w_imp[idx] * qv * qv;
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
                eff[g] = df * AQ_DEV_SUB16[q];
            }
        }

        float sw[16];
        for (int g = 0; g < ng; ++g) {
            float e = eff[g];
            float gs = 0.0f;
            for (int j = 0; j < gsize; ++j) {
                int idx = g * gsize + j;
                int c = aq_dev_encode_val(t, (e > 0.0f) ? (xb[idx] / e) : 0.0f);
                codes[idx] = c;
                float qv = aq_dev_book_val(t, c);
                gs += w_imp[idx] * qv * qv;
            }
            sw[g] = (gs > 0.0f) ? gs : 1.0f;
        }

        uint8_t dummy_L[16];
        float dm_raw = aq_dev_make_qp_quants(ng, 16, opt_scale, dummy_L, sw);
        uint16_t cand_d16[2] = { aq_dev_f32_to_f16_bits(d), aq_dev_f32_to_f16_bits(dm_raw * 16.0f) };

        for (int di = 0; di < 2; ++di) {
            uint16_t cd16 = cand_d16[di];
            float cdf = aq_dev_f16_bits_to_f32(cd16);
            uint8_t csq[16];
            float err = 0.0f;
            for (int g = 0; g < ng; ++g) {
                int bq = (cdf > 0.0f) ? ((int)lrintf((opt_scale[g] / cdf) * 16.0f) - 1) : 0;
                if (bq < 0) bq = 0; if (bq > 15) bq = 15;
                int qlo = (bq > 0) ? bq - 1 : 0, qhi = (bq < 15) ? bq + 1 : 15;
                float bgerr = 1e30f;
                int cq = bq;
                for (int q = qlo; q <= qhi; ++q) {
                    float e = cdf * AQ_DEV_SUB16[q];
                    float gerr = 0.0f;
                    for (int j = 0; j < gsize; ++j) {
                        int idx = g * gsize + j;
                        float diff = xb[idx] - e * aq_dev_book_val(t, codes[idx]);
                        gerr += w_imp[idx] * diff * diff;
                    }
                    if (gerr < bgerr) { bgerr = gerr; cq = q; }
                }
                csq[g] = (uint8_t)cq;
                err += bgerr;
            }
            if (err < best_err) {
                best_err = err;
                best_d16 = cd16;
                for (int g = 0; g < ng; ++g) best_sq[g] = csq[g];
                for (int i = 0; i < qk; ++i) best_codes[i] = codes[i];
            }
        }
    }

    float best_df = aq_dev_f16_bits_to_f32(best_d16);
    for (int g = 0; g < ng; ++g) {
        float e = best_df * AQ_DEV_SUB16[best_sq[g]];
        for (int j = 0; j < gsize; ++j) {
            int idx = g * gsize + j;
            best_codes[idx] = (uint8_t)aq_dev_encode_val(t, (e > 0.0f) ? (xb[idx] / e) : 0.0f);
        }
    }

    raw[0] = (uint8_t)(best_d16 & 0xFFu);
    raw[1] = (uint8_t)((best_d16 >> 8) & 0xFFu);
    for (int g = 0; g < (ng + 1) / 2; ++g) sub[g] = 0;
    for (int g = 0; g < ng; ++g) sub[g >> 1] |= (uint8_t)(best_sq[g] << ((g & 1) * 4));

    if (t == AQ_TYPE_AQ2) {
        for (int i = 0; i < 32; ++i) qs[i] = 0;
        for (int i = 0; i < 128; ++i) qs[i >> 2] |= (uint8_t)((best_codes[i] & 3) << ((i & 3) * 2));
    } else if (t == AQ_TYPE_AQ3 || t == AQ_TYPE_AQ3S8) {
        for (int i = 0; i < 48; ++i) qs[i] = 0;
        uint8_t * hi = qs + 32;
        for (int i = 0; i < 128; ++i) {
            int c = best_codes[i];
            qs[i >> 2] |= (uint8_t)((c & 3) << ((i & 3) * 2));
            if (c & 4) hi[i >> 3] |= (uint8_t)(1u << (i & 7));
        }
    } else if (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) {
        for (int i = 0; i < 16; ++i) qs[i] = 0;
        for (int i = 0; i < 32; ++i) qs[i >> 1] |= (uint8_t)((best_codes[i] & 15) << ((i & 1) * 4));
    } else {
        for (int i = 0; i < 80; ++i) qs[i] = 0;
        uint8_t * hi = qs + 64;
        for (int i = 0; i < 128; ++i) {
            int c = best_codes[i];
            qs[i >> 1] |= (uint8_t)((c & 15) << ((i & 1) * 4));
            if (c & 16) hi[i >> 3] |= (uint8_t)(1u << (i & 7));
        }
    }
}

__global__ static void k_aq_quantize_general(int t, const float * __restrict__ x, uint8_t * __restrict__ dst,
                                             int64_t nb, const float * __restrict__ imatrix, int64_t row_k) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    int qk = (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) ? 32 : 128;
    size_t ts = (t == AQ_TYPE_AQ2) ? 38 : (t == AQ_TYPE_AQ3) ? 54 : (t == AQ_TYPE_AQ3S8) ? 60 :
                (t == AQ_TYPE_AQ4) ? 19 : (t == AQ_TYPE_AQ4S8) ? 20 : 86;
    const float * xb = x + b * qk;
    const float * wb = imatrix ? (imatrix + ((b * qk) % row_k)) : nullptr;
    aq_dev_quantize_general_block(t, xb, wb, dst + (size_t)b * ts);
}

__global__ static void k_aq_quantize_aq2h(int is_s8, const float * __restrict__ x, uint8_t * __restrict__ dst, int64_t nb) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    float rot[128];
    const float * xb = x + b * 128;
    for (int i = 0; i < 128; ++i) rot[i] = xb[i];
    aq_dev_fwht_128(rot);
    if (is_s8) {
        aq_dev_quantize_qkx3_block(2, rot, nullptr, dst + (size_t)b * sizeof(block_aq2s8));
    } else {
        aq_dev_quantize_general_block(AQ_TYPE_AQ2, rot, nullptr, dst + (size_t)b * sizeof(block_aq2));
    }
}

__global__ static void k_aq_quantize_aq2t(const float * __restrict__ x, uint8_t * __restrict__ dst, int64_t nb) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    float rot[128], rot_imp[128];
    const float * xb = x + b * 128;
    float sum2 = 0.0f;
    for (int i = 0; i < 128; ++i) rot[i] = xb[i];
    aq_dev_fwht_128(rot);
    for (int i = 0; i < 128; ++i) sum2 += rot[i] * rot[i];
    float sigma2 = sum2 * (1.0f / 128.0f);
    for (int i = 0; i < 128; ++i) rot_imp[i] = sqrtf(sigma2 + rot[i] * rot[i]) + 1e-12f;

    float base_scale[8];
    for (int g = 0; g < 8; ++g) {
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) {
            float a = fabsf(rot[g * 16 + j]);
            if (a > amax) amax = a;
        }
        base_scale[g] = amax;
    }

    const float CLIPS[3] = { 1.0f, 0.90f, 0.80f };
    float best_err = 1e30f;
    uint16_t best_d16 = 0;
    uint8_t best_sq[8] = {0};
    uint8_t best_codes[128];
    for (int i = 0; i < 128; ++i) best_codes[i] = 0;

    uint8_t prev_st[128][8];
    uint8_t prev_code[128][8];

    for (int ci = 0; ci < 3; ++ci) {
        float clip = CLIPS[ci];
        float d = 0.0f;
        for (int g = 0; g < 8; ++g) {
            float sg = base_scale[g] * clip;
            if (sg > d) d = sg;
        }
        uint16_t d16 = aq_dev_f32_to_f16_bits(d);
        float df = aq_dev_f16_bits_to_f32(d16);
        float eff[8];
        for (int g = 0; g < 8; ++g) {
            int q = (df > 0.0f) ? ((int)lrintf(((base_scale[g] * clip) / df) * 16.0f) - 1) : 0;
            if (q < 0) q = 0; if (q > 15) q = 15;
            eff[g] = df * AQ_DEV_SUB16[q];
        }

        float cost[8];
        for (int st = 0; st < 8; ++st) cost[st] = (st == 0) ? 0.0f : 1e30f;
        for (int i = 0; i < 128; ++i) {
            float e = eff[i >> 4];
            float w = rot[i];
            float imp = rot_imp[i];
            float ncost[8];
            for (int st = 0; st < 8; ++st) ncost[st] = 1e30f;

            float c_err[4];
            int c_b1[4];
            for (int coset = 0; coset < 4; ++coset) {
                float be = 1e30f;
                int bb1 = 0;
                for (int b1 = 0; b1 < 2; ++b1) {
                    float diff = w - e * AQ_DEV_BOOK_N3[coset + b1 * 4];
                    float err = imp * diff * diff;
                    if (err < be) { be = err; bb1 = b1; }
                }
                c_err[coset] = be;
                c_b1[coset] = bb1;
            }
            for (int st = 0; st < 8; ++st) {
                if (cost[st] >= 1e29f) continue;
                for (int b0 = 0; b0 < 2; ++b0) {
                    int coset = aq_dev_tcq_coset(st, b0);
                    int nst = ((st << 1) | b0) & 7;
                    float cand = cost[st] + c_err[coset];
                    if (cand < ncost[nst]) {
                        ncost[nst] = cand;
                        prev_st[i][nst] = (uint8_t)st;
                        prev_code[i][nst] = (uint8_t)((c_b1[coset] << 1) | b0);
                    }
                }
            }
            for (int st = 0; st < 8; ++st) cost[st] = ncost[st];
        }

        int best_st = 0;
        for (int st = 1; st < 8; ++st) if (cost[st] < cost[best_st]) best_st = st;
        uint8_t codes[128];
        int cur = best_st;
        for (int i = 127; i >= 0; --i) {
            codes[i] = prev_code[i][cur];
            cur = prev_st[i][cur];
        }

        float opt_scale[8], sw_2t[8];
        int st_fwd = 0;
        for (int g = 0; g < 8; ++g) {
            float num = 0.0f, den = 0.0f, gs = 0.0f;
            for (int j = 0; j < 16; ++j) {
                int idx = g * 16 + j;
                int code = codes[idx];
                int b0 = code & 1, b1 = code >> 1;
                int coset = aq_dev_tcq_coset(st_fwd, b0);
                float qv = AQ_DEV_BOOK_N3[coset + b1 * 4];
                st_fwd = ((st_fwd << 1) | b0) & 7;
                float imp = rot_imp[idx];
                num += imp * rot[idx] * qv;
                den += imp * qv * qv;
                gs += imp;
            }
            opt_scale[g] = (den > 1e-12f && num > 0.0f) ? (num / den) : eff[g];
            sw_2t[g] = (gs > 0.0f) ? gs : 1.0f;
        }
        uint8_t dummy_2t[8];
        float dm_2t = aq_dev_make_qp_quants(8, 16, opt_scale, dummy_2t, sw_2t);
        uint16_t d16_r = aq_dev_f32_to_f16_bits(dm_2t * 16.0f);
        float df_r = aq_dev_f16_bits_to_f32(d16_r);
        uint8_t sq_r[8];
        float err_r = 0.0f;
        st_fwd = 0;
        for (int g = 0; g < 8; ++g) {
            int q0 = (df_r > 0.0f) ? ((int)lrintf((opt_scale[g] / df_r) * 16.0f) - 1) : 0;
            if (q0 < 0) q0 = 0; if (q0 > 15) q0 = 15;
            sq_r[g] = (uint8_t)q0;
            float e = df_r * AQ_DEV_SUB16[q0];
            for (int j = 0; j < 16; ++j) {
                int idx = g * 16 + j;
                int code = codes[idx];
                int b0 = code & 1, b1 = code >> 1;
                int coset = aq_dev_tcq_coset(st_fwd, b0);
                float qv = AQ_DEV_BOOK_N3[coset + b1 * 4];
                st_fwd = ((st_fwd << 1) | b0) & 7;
                float diff = rot[idx] - e * qv;
                err_r += rot_imp[idx] * diff * diff;
            }
        }
        if (err_r < best_err) {
            best_err = err_r;
            best_d16 = d16_r;
            for (int g = 0; g < 8; ++g) best_sq[g] = sq_r[g];
            for (int i = 0; i < 128; ++i) best_codes[i] = codes[i];
        }
    }

    block_aq2 * out = (block_aq2 *)(dst + (size_t)b * sizeof(block_aq2));
    out->d = best_d16;
    for (int g = 0; g < 4; ++g) out->sub[g] = (uint8_t)(best_sq[2 * g] | (best_sq[2 * g + 1] << 4));
    for (int i = 0; i < 32; ++i) out->qs[i] = 0;
    for (int i = 0; i < 128; ++i) out->qs[i >> 2] |= (uint8_t)((best_codes[i] & 3) << ((i & 3) * 2));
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
        k_aq_quantize_qkx3<<<blocks, threads, 0, stream>>>(2, d_x, (uint8_t *)d_dst, nb, d_imatrix, row_k);
    } else if (t == AQ_TYPE_AQ3S8) {
        k_aq_quantize_qkx3<<<blocks, threads, 0, stream>>>(3, d_x, (uint8_t *)d_dst, nb, d_imatrix, row_k);
    } else if (t == AQ_TYPE_AQ2H || t == AQ_TYPE_AQ2S8H) {
        k_aq_quantize_aq2h<<<blocks, threads, 0, stream>>>(t == AQ_TYPE_AQ2S8H ? 1 : 0, d_x, (uint8_t *)d_dst, nb);
    } else if (t == AQ_TYPE_AQ2T) {
        k_aq_quantize_aq2t<<<blocks, threads, 0, stream>>>(d_x, (uint8_t *)d_dst, nb);
    } else {
        k_aq_quantize_general<<<blocks, threads, 0, stream>>>((int)t, d_x, (uint8_t *)d_dst, nb, d_imatrix, row_k);
    }
}
