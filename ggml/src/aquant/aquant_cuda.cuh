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

__global__ static void k_aq_dequantize(int t, const uint8_t * __restrict__ src, float * __restrict__ dst, int64_t k) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k) return;
    int qk = (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) ? 32 : 128;
    size_t ts = (t == AQ_TYPE_AQ1) ? 24 : (t == AQ_TYPE_AQ2) ? 38 : (t == AQ_TYPE_AQ2S8) ? 44 :
                (t == AQ_TYPE_AQ3) ? 54 : (t == AQ_TYPE_AQ3S8) ? 58 : (t == AQ_TYPE_AQ4) ? 19 :
                (t == AQ_TYPE_AQ4S8) ? 20 : 86;
    int64_t b = idx / qk;
    int i = (int)(idx % qk);
    dst[idx] = aq_dev_decode_elem(t, src + b * ts, i);
}

// One warp (32 threads) per output row for fast GEMV (y = W * x)
__global__ static void k_aq_gemv_f32(int t, const uint8_t * __restrict__ w, const float * __restrict__ x,
                                     float * __restrict__ y, int nrows, int ncols) {
    int row = blockIdx.x;
    if (row >= nrows) return;
    int qk = (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) ? 32 : 128;
    size_t ts = (t == AQ_TYPE_AQ1) ? 22 : (t == AQ_TYPE_AQ2) ? 38 : (t == AQ_TYPE_AQ2S8) ? 42 :
                (t == AQ_TYPE_AQ3) ? 54 : (t == AQ_TYPE_AQ3S8) ? 58 : (t == AQ_TYPE_AQ4) ? 19 :
                (t == AQ_TYPE_AQ4S8) ? 20 : 86;
    int nb = ncols / qk;
    const uint8_t * row_ptr = w + (size_t)row * (size_t)nb * ts;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = row_ptr + (size_t)b * ts;
        for (int i = threadIdx.x; i < qk; i += blockDim.x) {
            sum += aq_dev_decode_elem(t, blk, i) * x[b * qk + i];
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }
    if (threadIdx.x == 0) y[row] = sum;
}
