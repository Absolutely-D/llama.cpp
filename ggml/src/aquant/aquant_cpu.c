#include "aquant.h"

#include <math.h>
#include <string.h>

static inline float aq_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static inline uint16_t aq_fp32_to_fp16(float v) {
    uint32_t f;
    memcpy(&f, &v, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static const float AQ_SUB16[16] = {
    1.0f/16.0f,  2.0f/16.0f,  3.0f/16.0f,  4.0f/16.0f,
    5.0f/16.0f,  6.0f/16.0f,  7.0f/16.0f,  8.0f/16.0f,
    9.0f/16.0f,  10.0f/16.0f, 11.0f/16.0f, 12.0f/16.0f,
    13.0f/16.0f, 14.0f/16.0f, 15.0f/16.0f, 16.0f/16.0f,
};

static const float AQ_BOOK_N1[2] = { -1.0f, 1.0f };
static const float AQ_BOOK_N2[4] = { -1.0f, -2.0f/7.0f, 2.0f/7.0f, 1.0f };
static const float AQ_BOOK_N3[8] = {
    -1.0f, -0.625f, -0.34375f, -0.109375f, 0.109375f, 0.34375f, 0.625f, 1.0f
};
static const float AQ_BOOK_N4[16] = {
    -1.000f, -0.787f, -0.630f, -0.504f, -0.394f, -0.291f, -0.197f, -0.094f,
     0.094f,  0.197f,  0.291f,  0.394f,  0.504f,  0.630f,  0.787f,  1.000f
};

static inline float aq_book_val(enum aq_type t, int c) {
    switch (t) {
        case AQ_TYPE_AQ1:   return AQ_BOOK_N1[c & 1];
        case AQ_TYPE_AQ2:
        case AQ_TYPE_AQ2S8: return AQ_BOOK_N2[c & 3];
        case AQ_TYPE_AQ3:
        case AQ_TYPE_AQ3S8: return AQ_BOOK_N3[c & 7];
        case AQ_TYPE_AQ4:
        case AQ_TYPE_AQ4S8: return AQ_BOOK_N4[c & 15];
        case AQ_TYPE_AQ5:   return (2.0f * (float)(c & 31) - 31.0f) / 31.0f;
        default:            return 0.0f;
    }
}

static inline int aq_nearest(float v, const float * book, int n) {
    int best = 0;
    float bd = fabsf(v - book[0]);
    for (int i = 1; i < n; ++i) {
        float d = fabsf(v - book[i]);
        if (d < bd) { bd = d; best = i; }
    }
    return best;
}

static inline int aq_encode_val(enum aq_type t, float v) {
    switch (t) {
        case AQ_TYPE_AQ1:   return (v >= 0.0f) ? 1 : 0;
        case AQ_TYPE_AQ2:
        case AQ_TYPE_AQ2S8: return aq_nearest(v, AQ_BOOK_N2, 4);
        case AQ_TYPE_AQ3:
        case AQ_TYPE_AQ3S8: return aq_nearest(v, AQ_BOOK_N3, 8);
        case AQ_TYPE_AQ4:
        case AQ_TYPE_AQ4S8: return aq_nearest(v, AQ_BOOK_N4, 16);
        case AQ_TYPE_AQ5: {
            int c = (int)lrintf((v * 31.0f + 31.0f) * 0.5f);
            if (c < 0) c = 0;
            if (c > 31) c = 31;
            return c;
        }
        default: return 0;
    }
}


static inline void aq_fwht_128(float * v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv_sqrt128 = 0.08838834764831844f; // 1.0 / sqrt(128.0)
    for (int i = 0; i < 128; ++i) v[i] *= inv_sqrt128;
}

int aq_block_size(enum aq_type t) {
    return (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) ? 32 : 128;
}

size_t aq_type_size(enum aq_type t) {
    switch (t) {
        case AQ_TYPE_AQ1:   return sizeof(block_aq1);
        case AQ_TYPE_AQ2:
        case AQ_TYPE_AQ2H:
        case AQ_TYPE_AQ2T:  return sizeof(block_aq2);
        case AQ_TYPE_AQ2S8:
        case AQ_TYPE_AQ2S8H: return sizeof(block_aq2s8);
        case AQ_TYPE_AQ3:   return sizeof(block_aq3);
        case AQ_TYPE_AQ3S8: return sizeof(block_aq3s8);
        case AQ_TYPE_AQ4:   return sizeof(block_aq4);
        case AQ_TYPE_AQ4S8: return sizeof(block_aq4s8);
        case AQ_TYPE_AQ5:   return sizeof(block_aq5);
        default:            return 0;
    }
}

const char * aq_type_name(enum aq_type t) {
    switch (t) {
        case AQ_TYPE_AQ1:   return "aq1";
        case AQ_TYPE_AQ2:    return "aq2";
        case AQ_TYPE_AQ2H:   return "aq2h";
        case AQ_TYPE_AQ2S8:  return "aq2s8";
        case AQ_TYPE_AQ2S8H: return "aq2s8h";
        case AQ_TYPE_AQ2T:   return "aq2t";
        case AQ_TYPE_AQ3:   return "aq3";
        case AQ_TYPE_AQ3S8: return "aq3s8";
        case AQ_TYPE_AQ4:   return "aq4";
        case AQ_TYPE_AQ4S8: return "aq4s8";
        case AQ_TYPE_AQ5:   return "aq5";
        default:            return "unknown";
    }
}

static inline int aq_nlevels(enum aq_type t) {
    switch (t) {
        case AQ_TYPE_AQ1:   return 2;
        case AQ_TYPE_AQ2:
        case AQ_TYPE_AQ2S8: return 4;
        case AQ_TYPE_AQ3:
        case AQ_TYPE_AQ3S8: return 8;
        case AQ_TYPE_AQ4:
        case AQ_TYPE_AQ4S8: return 16;
        case AQ_TYPE_AQ5:   return 32;
        default:            return 2;
    }
}

static double aq_eval_for_d16(
    enum aq_type t, int gsize, int ng,
    const float * xb, const float * wb,
    const float * opt_scale, const int * codes,
    uint16_t d16, uint8_t * out_sq
) {
    float df = aq_fp16_to_fp32(d16);
    double total_err = 0.0;
    for (int g = 0; g < ng; ++g) {
        int best_q = (df > 0.0f) ? ((int)lrintf((opt_scale[g] / df) * 16.0f) - 1) : 0;
        if (best_q < 0) best_q = 0;
        if (best_q > 15) best_q = 15;

        int qlo = (best_q > 0) ? (best_q - 1) : 0;
        int qhi = (best_q < 15) ? (best_q + 1) : 15;
        double best_gerr = 1e300;
        int chosen_q = best_q;
        for (int q = qlo; q <= qhi; ++q) {
            float e = df * AQ_SUB16[q];
            double gerr = 0.0;
            for (int j = 0; j < gsize; ++j) {
                int idx = g * gsize + j;
                float imp = wb ? wb[idx] : (xb[idx] * xb[idx] + 1e-12f);
                float diff = xb[idx] - e * aq_book_val(t, codes[idx]);
                gerr += (double)imp * (double)diff * (double)diff;
            }
            if (gerr < best_gerr) {
                best_gerr = gerr;
                chosen_q = q;
            }
        }
        out_sq[g] = (uint8_t)chosen_q;
        total_err += best_gerr;
    }
    return total_err;
}

static float aq_make_qp_quants(int n, int nmax, const float * x, uint8_t * L, const float * quant_weights);

static double aq_fit_and_eval(
    enum aq_type t, int gsize, int ng,
    const float * xb, const float * wb,
    const float * opt_scale, const int * codes,
    uint16_t * out_d16, uint8_t * out_sq
) {
    float d = 0.0f;
    float sw[16];
    for (int g = 0; g < ng; ++g) {
        if (opt_scale[g] > d) d = opt_scale[g];
        float gsum = 0.0f;
        for (int j = 0; j < gsize; ++j) {
            int idx = g * gsize + j;
            float imp = wb ? wb[idx] : (xb[idx] * xb[idx] + 1e-12f);
            float qv = aq_book_val(t, codes[idx]);
            gsum += imp * qv * qv;
        }
        sw[g] = (gsum > 0.0f) ? gsum : 1.0f;
    }
    uint16_t base_d16 = aq_fp32_to_fp16(d);
    double best_err = aq_eval_for_d16(t, gsize, ng, xb, wb, opt_scale, codes, base_d16, out_sq);
    *out_d16 = base_d16;

    uint8_t dummy_L[16];
    float dm_raw = aq_make_qp_quants(ng, 16, opt_scale, dummy_L, sw);
    uint16_t qp_d16 = aq_fp32_to_fp16(dm_raw * 16.0f);
    if (qp_d16 != base_d16) {
        uint8_t qp_sq[16];
        double qp_err = aq_eval_for_d16(t, gsize, ng, xb, wb, opt_scale, codes, qp_d16, qp_sq);
        if (qp_err < best_err) {
            best_err = qp_err;
            *out_d16 = qp_d16;
            memcpy(out_sq, qp_sq, (size_t)ng);
        }
    }
    return best_err;
}

// JointQ-style clip-optimize + best-response +-1 local search + GSQ exact-FP16-export accept guard

static inline int aq_tcq_coset(int state, int b0) {
    return ((state & 1) << 1) | (((state >> 1) ^ (state >> 2) ^ b0) & 1);
}

static void aq_quantize_aq2t_row(const float * x, void * dst, int64_t k, const float * imatrix) {
    int64_t nb = k / 128;
    static const float CLIPS[3] = { 1.0f, 0.90f, 0.80f };
    for (int64_t b = 0; b < nb; ++b) {
        float rot[128];
        memcpy(rot, x + b * 128, 128 * sizeof(float));
        aq_fwht_128(rot);

        block_aq2 * out = (block_aq2 *)((uint8_t *)dst + (size_t)b * sizeof(block_aq2));

        float base_scale[8];
        for (int g = 0; g < 8; ++g) {
            float amax = 0.0f;
            for (int j = 0; j < 16; ++j) {
                float a = fabsf(rot[g * 16 + j]);
                if (a > amax) amax = a;
            }
            base_scale[g] = amax;
        }

        double best_err = 1e300;
        uint16_t best_d16 = 0;
        uint8_t best_sq[8];
        uint8_t best_codes[128];
        memset(best_sq, 0, sizeof(best_sq));
        memset(best_codes, 0, sizeof(best_codes));

        for (int ci = 0; ci < 3; ++ci) {
            float clip = CLIPS[ci];
            float d = 0.0f;
            for (int g = 0; g < 8; ++g) {
                float sg = base_scale[g] * clip;
                if (sg > d) d = sg;
            }
            uint16_t d16 = aq_fp32_to_fp16(d);
            float df = aq_fp16_to_fp32(d16);
            uint8_t sq[8];
            float eff[8];
            for (int g = 0; g < 8; ++g) {
                int q = (df > 0.0f) ? ((int)lrintf(((base_scale[g] * clip) / df) * 16.0f) - 1) : 0;
                if (q < 0) q = 0; if (q > 15) q = 15;
                sq[g] = (uint8_t)q;
                eff[g] = df * AQ_SUB16[q];
            }

            double cost[8];
            for (int st = 0; st < 8; ++st) cost[st] = (st == 0) ? 0.0 : 1e300;
            uint8_t prev_st[128][8];
            uint8_t prev_code[128][8];

            float rot_imp[128];
            {
                double s2 = 0.0;
                for (int i = 0; i < 128; ++i) s2 += (double)rot[i] * (double)rot[i];
                float sigma2 = (float)(s2 / 128.0);
                for (int i = 0; i < 128; ++i) rot_imp[i] = sqrtf(sigma2 + rot[i] * rot[i]) + 1e-12f;
            }
            for (int i = 0; i < 128; ++i) {
                float e = eff[i >> 4];
                float w = rot[i];
                float imp = rot_imp[i];
                double ncost[8];
                for (int st = 0; st < 8; ++st) ncost[st] = 1e300;

                double c_err[4];
                int c_b1[4];
                for (int coset = 0; coset < 4; ++coset) {
                    double be = 1e300;
                    int bb1 = 0;
                    for (int b1 = 0; b1 < 2; ++b1) {
                        float diff = w - e * AQ_BOOK_N3[coset + b1 * 4];
                        double err = (double)imp * (double)diff * (double)diff;
                        if (err < be) { be = err; bb1 = b1; }
                    }
                    c_err[coset] = be;
                    c_b1[coset] = bb1;
                }

                for (int st = 0; st < 8; ++st) {
                    if (cost[st] >= 1e299) continue;
                    for (int b0 = 0; b0 < 2; ++b0) {
                        int coset = aq_tcq_coset(st, b0);
                        int nst = ((st << 1) | b0) & 7;
                        double cand = cost[st] + c_err[coset];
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
            for (int st = 1; st < 8; ++st) {
                if (cost[st] < cost[best_st]) best_st = st;
            }
            uint8_t codes[128];
            int cur = best_st;
            for (int i = 127; i >= 0; --i) {
                codes[i] = prev_code[i][cur];
                cur = prev_st[i][cur];
            }

            float opt_scale[8];
            int st_fwd = 0;
            for (int g = 0; g < 8; ++g) {
                double num = 0.0, den = 0.0;
                for (int j = 0; j < 16; ++j) {
                    int idx = g * 16 + j;
                    int code = codes[idx];
                    int b0 = code & 1;
                    int b1 = code >> 1;
                    int coset = aq_tcq_coset(st_fwd, b0);
                    float qv = AQ_BOOK_N3[coset + b1 * 4];
                    st_fwd = ((st_fwd << 1) | b0) & 7;
                    float imp = rot_imp[idx];
                    num += (double)imp * (double)rot[idx] * (double)qv;
                    den += (double)imp * (double)qv * (double)qv;
                }
                opt_scale[g] = (den > 1e-12 && num > 0.0) ? (float)(num / den) : eff[g];
            }
            float sw_2t[8];
            for (int g = 0; g < 8; ++g) {
                float gs = 0.0f;
                for (int j = 0; j < 16; ++j) gs += rot_imp[g * 16 + j];
                sw_2t[g] = (gs > 0.0f) ? gs : 1.0f;
            }
            uint8_t dummy_2t[8];
            float dm_2t = aq_make_qp_quants(8, 16, opt_scale, dummy_2t, sw_2t);
            float d_refit = dm_2t * 16.0f;
            uint16_t d16_r = aq_fp32_to_fp16(d_refit);
            float df_r = aq_fp16_to_fp32(d16_r);
            uint8_t sq_r[8];
            double err_r = 0.0;
            st_fwd = 0;
            for (int g = 0; g < 8; ++g) {
                int q0 = (df_r > 0.0f) ? ((int)lrintf((opt_scale[g] / df_r) * 16.0f) - 1) : 0;
                if (q0 < 0) q0 = 0; if (q0 > 15) q0 = 15;
                sq_r[g] = (uint8_t)q0;
                float e = df_r * AQ_SUB16[q0];
                for (int j = 0; j < 16; ++j) {
                    int idx = g * 16 + j;
                    int code = codes[idx];
                    int b0 = code & 1;
                    int b1 = code >> 1;
                    int coset = aq_tcq_coset(st_fwd, b0);
                    float qv = AQ_BOOK_N3[coset + b1 * 4];
                    st_fwd = ((st_fwd << 1) | b0) & 7;
                    float diff = rot[idx] - e * qv;
                    err_r += (double)rot_imp[idx] * (double)diff * (double)diff;
                }
            }

            if (err_r < best_err) {
                best_err = err_r;
                best_d16 = d16_r;
                memcpy(best_sq, sq_r, 8);
                memcpy(best_codes, codes, 128);
            }
        }

        out->d = best_d16;
        memset(out->sub, 0, 4);
        for (int g = 0; g < 8; ++g) out->sub[g >> 1] |= (uint8_t)(best_sq[g] << ((g & 1) * 4));
        memset(out->qs, 0, 32);
        for (int i = 0; i < 128; ++i) out->qs[i >> 2] |= (uint8_t)((best_codes[i] & 3) << ((i & 3) * 2));

        if (imatrix) {
            const float * wb = imatrix + b * 128;
            float w_bar = 0.0f;
            for (int i = 0; i < 128; ++i) w_bar += wb[i];
            w_bar *= (1.0f / 128.0f);
            if (w_bar > 1e-12f) {
                float x_hat[128];
                aq_dequantize_row(AQ_TYPE_AQ2T, out, x_hat, 128);
                double err0 = 0.0;
                float grad[128];
                for (int i = 0; i < 128; ++i) {
                    float diff = x[b * 128 + i] - x_hat[i];
                    err0 += (double)wb[i] * (double)diff * (double)diff;
                    grad[i] = wb[i] * diff;
                }
                aq_fwht_128(grad);
                float x_adj[128];
                for (int i = 0; i < 128; ++i) x_adj[i] = rot[i] + 0.5f * grad[i] / w_bar;
                aq_fwht_128(x_adj);
                block_aq2 cand;
                aq_quantize_aq2t_row(x_adj, &cand, 128, NULL);
                float x_hat2[128];
                aq_dequantize_row(AQ_TYPE_AQ2T, &cand, x_hat2, 128);
                double err1 = 0.0;
                for (int i = 0; i < 128; ++i) {
                    float diff = x[b * 128 + i] - x_hat2[i];
                    err1 += (double)wb[i] * (double)diff * (double)diff;
                }
                if (err1 < err0) *out = cand;
            }
        }
    }
}

static void aq_quantize_aq1_row(const float * x, void * dst, int64_t k, const float * imatrix) {
    int64_t nb = k / 128;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 128;
        const float * wb = imatrix ? (imatrix + b * 128) : NULL;
        block_aq1 * out = (block_aq1 *)((uint8_t *)dst + (size_t)b * sizeof(block_aq1));

        double sw = 0.0, sx = 0.0;
        for (int i = 0; i < 128; ++i) {
            float imp = wb ? wb[i] : 1.0f;
            sw += (double)imp;
            sx += (double)imp * (double)xb[i];
        }
        float m = (sw > 1e-12) ? (float)(sx / sw) : 0.0f;

        float opt_scale[8];
        int codes[128];
        // 2-pass alternating optimization of (m, scale[g], codes)
        for (int it = 0; it < 2; ++it) {
            for (int g = 0; g < 8; ++g) {
                double num = 0.0, den = 0.0;
                for (int j = 0; j < 16; ++j) {
                    int idx = g * 16 + j;
                    float imp = wb ? wb[idx] : 1.0f;
                    float r = xb[idx] - m;
                    int c = (r >= 0.0f) ? 1 : 0;
                    codes[idx] = c;
                    float qv = (c ? 1.0f : -1.0f);
                    num += (double)imp * (double)r * (double)qv;
                    den += (double)imp;
                }
                opt_scale[g] = (den > 1e-12 && num > 0.0) ? (float)(num / den) : 0.0f;
            }
            // Re-solve m given codes and opt_scale
            double res_num = 0.0;
            for (int g = 0; g < 8; ++g) {
                for (int j = 0; j < 16; ++j) {
                    int idx = g * 16 + j;
                    float imp = wb ? wb[idx] : 1.0f;
                    float qv = codes[idx] ? 1.0f : -1.0f;
                    res_num += (double)imp * ((double)xb[idx] - (double)opt_scale[g] * (double)qv);
                }
            }
            m = (sw > 1e-12) ? (float)(res_num / sw) : m;
        }

        float d = 0.0f;
        for (int g = 0; g < 8; ++g) if (opt_scale[g] > d) d = opt_scale[g];
        uint16_t d16 = aq_fp32_to_fp16(d);
        uint16_t m16 = aq_fp32_to_fp16(m);
        float df = aq_fp16_to_fp32(d16);
        float mf = aq_fp16_to_fp32(m16);

        uint8_t sq[8];
        for (int g = 0; g < 8; ++g) {
            int best_q = (df > 0.0f) ? ((int)lrintf((opt_scale[g] / df) * 16.0f) - 1) : 0;
            if (best_q < 0) best_q = 0;
            if (best_q > 15) best_q = 15;
            int qlo = (best_q > 0) ? best_q - 1 : 0;
            int qhi = (best_q < 15) ? best_q + 1 : 15;
            double best_gerr = 1e300;
            int chosen_q = best_q;
            for (int q = qlo; q <= qhi; ++q) {
                float e = df * AQ_SUB16[q];
                double gerr = 0.0;
                for (int j = 0; j < 16; ++j) {
                    int idx = g * 16 + j;
                    float r = xb[idx] - mf;
                    int c = (r >= 0.0f) ? 1 : 0;
                    float diff = r - e * (c ? 1.0f : -1.0f);
                    float imp = wb ? wb[idx] : 1.0f;
                    gerr += (double)imp * (double)diff * (double)diff;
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
        memset(out->sub, 0, 4);
        for (int g = 0; g < 8; ++g) out->sub[g >> 1] |= (uint8_t)(sq[g] << ((g & 1) * 4));
        memset(out->qs, 0, 16);
        for (int i = 0; i < 128; ++i) if (codes[i]) out->qs[i >> 3] |= (uint8_t)(1u << (i & 7));
    }
}

static float aq_make_qp_quants(int n, int nmax, const float * x, uint8_t * L, const float * quant_weights) {
    float max = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (x[i] > max) max = x[i];
    }
    if (max == 0.0f) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.0f;
    }
    float iscale = nmax / max;
    for (int i = 0; i < n; ++i) L[i] = (uint8_t)lrintf(iscale * x[i]);
    float scale = 1.0f / iscale;
    float best_mse = 0.0f;
    for (int i = 0; i < n; ++i) {
        float diff = x[i] - scale * L[i];
        best_mse += quant_weights[i] * diff * diff;
    }
    for (int is = -4; is <= 4; ++is) {
        if (is == 0) continue;
        float iscale_is = (0.1f * is + nmax) / max;
        float sumlx = 0.0f, suml2 = 0.0f;
        for (int i = 0; i < n; ++i) {
            int l = (int)lrintf(iscale_is * x[i]);
            if (l > nmax) l = nmax;
            sumlx += quant_weights[i] * x[i] * l;
            suml2 += quant_weights[i] * l * l;
        }
        if (suml2 > 0.0f) {
            float sc = sumlx / suml2;
            float mse = 0.0f;
            for (int i = 0; i < n; ++i) {
                int l = (int)lrintf(iscale_is * x[i]);
                if (l > nmax) l = nmax;
                float diff = x[i] - sc * l;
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

static float aq_make_qkx3_quants(int n, int nmax, const float * x, const float * weights,
                                 uint8_t * L, float * the_min, float rmin, float rdelta, int nstep) {
    float min = x[0], max = x[0];
    float sum_w = weights[0], sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0.0f) min = 0.0f;
    if (max <= min) {
        memset(L, 0, (size_t)n);
        *the_min = -min;
        return 0.0f;
    }
    float iscale = nmax / (max - min);
    float scale = 1.0f / iscale;
    float best_mad = 0.0f;
    for (int i = 0; i < n; ++i) {
        int l = (int)lrintf(iscale * (x[i] - min));
        if (l < 0) l = 0; if (l > nmax) l = nmax;
        L[i] = (uint8_t)l;
        float diff = scale * l + min - x[i];
        best_mad += weights[i] * diff * diff;
    }
    for (int is = 0; is <= nstep; ++is) {
        float iscale_t = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        uint8_t Laux[16];
        for (int i = 0; i < n; ++i) {
            int l = (int)lrintf(iscale_t * (x[i] - min));
            if (l < 0) l = 0; if (l > nmax) l = nmax;
            Laux[i] = (uint8_t)l;
            float w = weights[i];
            sum_l  += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.0f) {
                this_min = 0.0f;
                this_scale = sum_xl / sum_l2;
            }
            float mad = 0.0f;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                mad += weights[i] * diff * diff;
            }
            if (mad < best_mad) {
                best_mad = mad;
                scale = this_scale;
                min = this_min;
                memcpy(L, Laux, (size_t)n);
            }
        }
    }
    *the_min = -min;
    return scale;
}

static void aq_quantize_qkx3_row(int nbits, const float * x, void * dst, int64_t k, const float * imatrix) {
    const int nmax = (1 << nbits) - 1;
    const size_t ts = (nbits == 2) ? sizeof(block_aq2s8) : sizeof(block_aq3s8);
    int64_t nb = k / 128;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 128;
        const float * wb = imatrix ? (imatrix + b * 128) : NULL;
        uint8_t * raw = (uint8_t *)dst + (size_t)b * ts;

        float sumx2 = 0.0f;
        for (int i = 0; i < 128; ++i) sumx2 += xb[i] * xb[i];
        float sigma2 = sumx2 / 128.0f;

        float scales[8], mins[8], sw[8], weights[128];
        uint8_t L[128], scq[8], mnq[8];
        for (int g = 0; g < 8; ++g) {
            sw[g] = 0.0f;
            for (int j = 0; j < 16; ++j) {
                int idx = g * 16 + j;
                float qw = wb ? wb[idx] : 1.0f;
                float w = qw * sqrtf(sigma2 + xb[idx] * xb[idx]);
                weights[idx] = w;
                sw[g] += w;
            }
            scales[g] = aq_make_qkx3_quants(16, nmax, xb + g * 16, weights + g * 16, L + g * 16, &mins[g], -0.9f, 0.05f, 36);
        }

        // Cross-group weighted fit for d and dmin (0..15 levels, q/15, matching Q2_K)
        float dm_raw = aq_make_qp_quants(8, 15, scales, scq, sw);
        float mm_raw = aq_make_qp_quants(8, 15, mins,   mnq, sw);
        uint16_t d16  = aq_fp32_to_fp16(dm_raw * 15.0f);
        uint16_t dm16 = aq_fp32_to_fp16(mm_raw * 15.0f);
        float df  = aq_fp16_to_fp32(d16);
        float dmf = aq_fp16_to_fp32(dm16);

        // Exact-FP16-export neighbor polish on (scq[g], mnq[g]) + optimal code re-snap
        for (int g = 0; g < 8; ++g) {
            int sq0 = (int)scq[g];
            if (sq0 < 0) sq0 = 0; if (sq0 > 15) sq0 = 15;
            int mq0 = (int)mnq[g];
            if (mq0 < 0) mq0 = 0; if (mq0 > 15) mq0 = 15;
            int slo = (sq0 > 0) ? sq0 - 1 : 0, shi = (sq0 < 15) ? sq0 + 1 : 15;
            int mlo = (mq0 > 0) ? mq0 - 1 : 0, mhi = (mq0 < 15) ? mq0 + 1 : 15;
            double best_gerr = 1e300;
            int bsq = sq0, bmq = mq0;
            for (int sqi = slo; sqi <= shi; ++sqi) {
                float es = df * ((float)sqi * (1.0f / 15.0f));
                for (int mqi = mlo; mqi <= mhi; ++mqi) {
                    float em = dmf * ((float)mqi * (1.0f / 15.0f));
                    double gerr = 0.0;
                    for (int j = 0; j < 16; ++j) {
                        int idx = g * 16 + j;
                        int c = (es > 0.0f) ? (int)lrintf((xb[idx] + em) / es) : 0;
                        if (c < 0) c = 0; if (c > nmax) c = nmax;
                        float diff = xb[idx] - (es * (float)c - em);
                        gerr += (double)weights[idx] * (double)diff * (double)diff;
                    }
                    if (gerr < best_gerr) { best_gerr = gerr; bsq = sqi; bmq = mqi; }
                }
            }
            scq[g] = (uint8_t)bsq;
            mnq[g] = (uint8_t)bmq;
            float es = df * ((float)bsq * (1.0f / 15.0f));
            float em = dmf * ((float)bmq * (1.0f / 15.0f));
            for (int j = 0; j < 16; ++j) {
                int idx = g * 16 + j;
                int c = (es > 0.0f) ? (int)lrintf((xb[idx] + em) / es) : 0;
                if (c < 0) c = 0; if (c > nmax) c = nmax;
                L[idx] = (uint8_t)c;
            }
        }

        memcpy(raw, &d16, 2);
        memcpy(raw + 2, &dm16, 2);
        uint8_t * scs = raw + 4;
        uint8_t * mns = raw + 8;
        uint8_t * qs  = raw + 12;
        for (int g = 0; g < 4; ++g) {
            scs[g] = (uint8_t)(scq[2 * g] | (scq[2 * g + 1] << 4));
            mns[g] = (uint8_t)(mnq[2 * g] | (mnq[2 * g + 1] << 4));
        }
        if (nbits == 2) {
            memset(qs, 0, 32);
            for (int i = 0; i < 128; ++i) {
                qs[i >> 2] |= (uint8_t)((L[i] & 3) << ((i & 3) * 2));
            }
        } else {
            memset(qs, 0, 48);
            uint8_t * hi = qs + 32;
            for (int i = 0; i < 128; ++i) {
                int c = L[i];
                qs[i >> 2] |= (uint8_t)((c & 3) << ((i & 3) * 2));
                if (c & 4) hi[i >> 3] |= (uint8_t)(1u << (i & 7));
            }
        }
    }
}

void aq_quantize_row_imatrix(enum aq_type t, const float * x, void * dst, int64_t k, const float * imatrix) {
    if (t == AQ_TYPE_AQ2H || t == AQ_TYPE_AQ2S8H) {
        enum aq_type base_t = (t == AQ_TYPE_AQ2H) ? AQ_TYPE_AQ2 : AQ_TYPE_AQ2S8;
        size_t ts_h = aq_type_size(base_t);
        int64_t nb_h = k / 128;
        float rot[128];
        for (int64_t b = 0; b < nb_h; ++b) {
            uint8_t * out_b = (uint8_t *)dst + (size_t)b * ts_h;
            memcpy(rot, x + b * 128, 128 * sizeof(float));
            aq_fwht_128(rot);
            aq_quantize_row_imatrix(base_t, rot, out_b, 128, NULL);
            if (imatrix) {
                const float * wb = imatrix + b * 128;
                float w_bar = 0.0f;
                for (int i = 0; i < 128; ++i) w_bar += wb[i];
                w_bar *= (1.0f / 128.0f);
                if (w_bar > 1e-12f) {
                    float x_hat[128];
                    aq_dequantize_row(t, out_b, x_hat, 128);
                    double err0 = 0.0;
                    float grad[128];
                    for (int i = 0; i < 128; ++i) {
                        float diff = x[b * 128 + i] - x_hat[i];
                        err0 += (double)wb[i] * (double)diff * (double)diff;
                        grad[i] = wb[i] * diff;
                    }
                    aq_fwht_128(grad);
                    float rot_adj[128];
                    for (int i = 0; i < 128; ++i) rot_adj[i] = rot[i] + 0.5f * grad[i] / w_bar;
                    uint8_t cand_b[64];
                    aq_quantize_row_imatrix(base_t, rot_adj, cand_b, 128, NULL);
                    float x_hat2[128];
                    aq_dequantize_row(t, cand_b, x_hat2, 128);
                    double err1 = 0.0;
                    for (int i = 0; i < 128; ++i) {
                        float diff = x[b * 128 + i] - x_hat2[i];
                        err1 += (double)wb[i] * (double)diff * (double)diff;
                    }
                    if (err1 < err0) memcpy(out_b, cand_b, ts_h);
                }
            }
        }
        return;
    }
    if (t == AQ_TYPE_AQ2T) { aq_quantize_aq2t_row(x, dst, k, imatrix); return; }
    if (t == AQ_TYPE_AQ1) { aq_quantize_aq1_row(x, dst, k, imatrix); return; }
    if (t == AQ_TYPE_AQ2S8) { aq_quantize_qkx3_row(2, x, dst, k, imatrix); return; }
    if (t == AQ_TYPE_AQ3S8) { aq_quantize_qkx3_row(3, x, dst, k, imatrix); return; }
    int qk = aq_block_size(t);
    int gsize = (t == AQ_TYPE_AQ2S8 || t == AQ_TYPE_AQ3S8 || t == AQ_TYPE_AQ4S8) ? 8 : 16;
    int ng = qk / gsize;
    int nlevels = aq_nlevels(t);
    size_t ts = aq_type_size(t);
    int64_t nb = k / qk;
    float diff_alpha = (t <= AQ_TYPE_AQ3S8) ? 0.15f : 0.0f;
    static const float CLIP_RATIOS[3] = { 1.0f, 0.85f, 0.72f };
    int nclips = (t <= AQ_TYPE_AQ3S8) ? 3 : 2;

    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * qk;
        const float * wb_in = imatrix ? (imatrix + b * qk) : NULL;
        float w_imp[128];
        {
            double s2 = 0.0;
            for (int i = 0; i < qk; ++i) s2 += (double)xb[i] * (double)xb[i];
            float sigma2 = (float)(s2 / (double)qk);
            for (int i = 0; i < qk; ++i) {
                float sw_i = sqrtf(sigma2 + xb[i] * xb[i]) + 1e-12f;
                w_imp[i] = wb_in ? (wb_in[i] * sw_i) : sw_i;
            }
        }
        const float * wb = w_imp;
        uint8_t * raw = (uint8_t *)dst + (size_t)b * ts;
        uint8_t * sub = raw + 2;
        uint8_t * qs  = sub + ((ng + 1) / 2);

        float base_scale[16];
        for (int g = 0; g < ng; ++g) {
            float acc = 0.0f;
            for (int j = 0; j < gsize; ++j) {
                float a = fabsf(xb[g * gsize + j]);
                if (t == AQ_TYPE_AQ1) acc += a;
                else if (a > acc) acc = a;
            }
            base_scale[g] = (t == AQ_TYPE_AQ1) ? (acc / (float)gsize) : acc;
        }

        double best_err = 1e300;
        uint16_t best_d16 = 0;
        uint8_t best_sq[16];
        int best_codes[128];
        memset(best_sq, 0, sizeof(best_sq));
        memset(best_codes, 0, sizeof(best_codes));

        for (int ci = 0; ci < nclips; ++ci) {
            float clip = CLIP_RATIOS[ci];
            float opt_scale[16];
            float d = 0.0f;
            for (int g = 0; g < ng; ++g) {
                opt_scale[g] = base_scale[g] * clip;
                if (opt_scale[g] > d) d = opt_scale[g];
            }

            uint16_t d16 = aq_fp32_to_fp16(d);
            float df = aq_fp16_to_fp32(d16);
            float eff[16];
            for (int g = 0; g < ng; ++g) {
                int q = (df > 0.0f) ? ((int)ceilf((opt_scale[g] / df) * 16.0f) - 1) : 0;
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                eff[g] = df * AQ_SUB16[q];
            }

            int codes[128];
            // 2-pass least-squares scale <-> code refinement
            for (int iter = 0; iter < 2; ++iter) {
                for (int g = 0; g < ng; ++g) {
                    double num = 0.0, den = 0.0;
                    float e = eff[g];
                    for (int j = 0; j < gsize; ++j) {
                        int idx = g * gsize + j;
                        float w = xb[idx];
                        float imp = wb ? wb[idx] : (xb[idx] * xb[idx] + 1e-12f);
                        int c = aq_encode_val(t, (e > 0.0f) ? (w / e) : 0.0f);
                        codes[idx] = c;
                        float qv = aq_book_val(t, c);
                        num += (double)imp * (double)w * (double)qv;
                        den += (double)imp * (double)qv * (double)qv;
                    }
                    opt_scale[g] = (den > 1e-12 && num > 0.0) ? (float)(num / den) : opt_scale[g];
                }
                d = 0.0f;
                for (int g = 0; g < ng; ++g) {
                    if (opt_scale[g] > d) d = opt_scale[g];
                }
                d16 = aq_fp32_to_fp16(d);
                df = aq_fp16_to_fp32(d16);
                for (int g = 0; g < ng; ++g) {
                    int q = (df > 0.0f) ? ((int)lrintf((opt_scale[g] / df) * 16.0f) - 1) : 0;
                    if (q < 0) q = 0;
                    if (q > 15) q = 15;
                        eff[g] = df * AQ_SUB16[q];
                }
            }

            // Re-encode at final eff[] and evaluate exact-export baseline for this clip
            for (int g = 0; g < ng; ++g) {
                float e = eff[g];
                for (int j = 0; j < gsize; ++j) {
                    int idx = g * gsize + j;
                    codes[idx] = aq_encode_val(t, (e > 0.0f) ? (xb[idx] / e) : 0.0f);
                }
            }

            uint16_t cand_d16;
            uint8_t cand_sq[16];
            double err = aq_fit_and_eval(t, gsize, ng, xb, wb, opt_scale, codes, &cand_d16, cand_sq);
            if (err < best_err) {
                best_err = err;
                best_d16 = cand_d16;
                memcpy(best_sq, cand_sq, (size_t)ng);
                memcpy(best_codes, codes, (size_t)qk * sizeof(int));
            }

            // JointQ-style best-response +-1 code local search with coupled optimal scale
            for (int g = 0; g < ng; ++g) {
                double num = 0.0, den = 0.0;
                for (int j = 0; j < gsize; ++j) {
                    int idx = g * gsize + j;
                    float imp = wb ? wb[idx] : (xb[idx] * xb[idx] + 1e-12f);
                    float qv = aq_book_val(t, codes[idx]);
                    num += (double)imp * (double)xb[idx] * (double)qv;
                    den += (double)imp * (double)qv * (double)qv;
                }
                for (int sweep = 0; sweep < 2; ++sweep) {
                    int changed = 0;
                    for (int j = 0; j < gsize; ++j) {
                        int idx = g * gsize + j;
                        int c0 = codes[idx];
                        float imp = wb ? wb[idx] : (xb[idx] * xb[idx] + 1e-12f);
                        float w = xb[idx];
                        float q0 = aq_book_val(t, c0);
                        double best_score = (den > 1e-12 && num > 0.0) ? ((num * num) / den) : 0.0;
                        int best_c = c0;
                        double best_num = num, best_den = den;

                        for (int delta = -1; delta <= 1; delta += 2) {
                            int c1 = c0 + delta;
                            if (c1 < 0 || c1 >= nlevels) continue;
                            float q1 = aq_book_val(t, c1);
                            double num1 = num + (double)imp * (double)w * (double)(q1 - q0);
                            double den1 = den + (double)imp * ((double)q1 * (double)q1 - (double)q0 * (double)q0);
                            if (den1 > 1e-12 && num1 > 0.0) {
                                double score1 = (num1 * num1) / den1;
                                if (score1 > best_score + 1e-12) {
                                    best_score = score1;
                                    best_c = c1;
                                    best_num = num1;
                                    best_den = den1;
                                }
                            }
                        }
                        if (best_c != c0) {
                            codes[idx] = best_c;
                            num = best_num;
                            den = best_den;
                            changed = 1;
                        }
                    }
                    if (!changed) break;
                }
                if (den > 1e-12 && num > 0.0) {
                    opt_scale[g] = (float)(num / den);
                }
            }

            err = aq_fit_and_eval(t, gsize, ng, xb, wb, opt_scale, codes, &cand_d16, cand_sq);
            if (err < best_err) {
                best_err = err;
                best_d16 = cand_d16;
                memcpy(best_sq, cand_sq, (size_t)ng);
                memcpy(best_codes, codes, (size_t)qk * sizeof(int));
            }

            // Also try importance-aware intra-group error diffusion (LDLQ-style feedback), guarded by exact export error
            if (diff_alpha > 0.0f) {
                static const float ALPHAS[2] = { 0.15f, 0.30f };
                float df_cand = aq_fp16_to_fp32(cand_d16);
                for (int ai = 0; ai < 2; ++ai) {
                    float alpha = ALPHAS[ai];
                    int diff_codes[128];
                    for (int g = 0; g < ng; ++g) {
                        float e = df_cand * AQ_SUB16[cand_sq[g]];
                        float err_carry = 0.0f;
                        for (int j = 0; j < gsize; ++j) {
                            int idx = g * gsize + j;
                            float target = xb[idx] + alpha * err_carry;
                            int c = aq_encode_val(t, (e > 0.0f) ? (target / e) : 0.0f);
                            diff_codes[idx] = c;
                            err_carry = xb[idx] - e * aq_book_val(t, c);
                        }
                    }
                    uint16_t diff_d16;
                    uint8_t diff_sq[16];
                    double diff_err = aq_fit_and_eval(t, gsize, ng, xb, wb, opt_scale, diff_codes, &diff_d16, diff_sq);
                    if (diff_err < best_err) {
                        best_err = diff_err;
                        best_d16 = diff_d16;
                        memcpy(best_sq, diff_sq, (size_t)ng);
                        memcpy(best_codes, diff_codes, (size_t)qk * sizeof(int));
                    }
                }
            }
        }

        // Single final +-2 ULP FP16 super-scale polish on the winning block
        if ((best_d16 & 0x7FFFu) > 2) {
            float win_scale[16];
            float df0 = aq_fp16_to_fp32(best_d16);
            for (int g = 0; g < ng; ++g) win_scale[g] = df0 * AQ_SUB16[best_sq[g]];
            uint16_t base_d16 = best_d16;
            uint8_t tmp_sq[16];
            for (int delta = -2; delta <= 2; ++delta) {
                if (delta == 0) continue;
                uint16_t cand_d16 = (uint16_t)((int)base_d16 + delta);
                if ((cand_d16 & 0x7C00u) == 0x7C00u) continue;
                double err = aq_eval_for_d16(t, gsize, ng, xb, wb, win_scale, best_codes, cand_d16, tmp_sq);
                if (err < best_err) {
                    best_err = err;
                    best_d16 = cand_d16;
                    for (int g = 0; g < ng; ++g) best_sq[g] = tmp_sq[g];
                }
            }
        }

        // Final discrete-scale code re-snap: ensure codes[] are optimal for the actual stored (best_d16, best_sq[])
        {
            float df_final = aq_fp16_to_fp32(best_d16);
            int snap_codes[128];
            double snap_err = 0.0;
            for (int g = 0; g < ng; ++g) {
                float e = df_final * AQ_SUB16[best_sq[g]];
                for (int j = 0; j < gsize; ++j) {
                    int idx = g * gsize + j;
                    int c = aq_encode_val(t, (e > 0.0f) ? (xb[idx] / e) : 0.0f);
                    snap_codes[idx] = c;
                    float imp = wb ? wb[idx] : (xb[idx] * xb[idx] + 1e-12f);
                    float diff = xb[idx] - e * aq_book_val(t, c);
                    snap_err += (double)imp * (double)diff * (double)diff;
                }
            }
            if (snap_err < best_err) {
                best_err = snap_err;
                memcpy(best_codes, snap_codes, (size_t)qk * sizeof(int));
            }
        }

        memcpy(raw, &best_d16, 2);
        memset(sub, 0, (size_t)((ng + 1) / 2));
        for (int g = 0; g < ng; ++g) {
            sub[g >> 1] |= (uint8_t)(best_sq[g] << ((g & 1) * 4));
        }

        if (t == AQ_TYPE_AQ1) {
            memset(qs, 0, 16);
            for (int i = 0; i < 128; ++i) {
                if (best_codes[i]) qs[i >> 3] |= (uint8_t)(1u << (i & 7));
            }
        } else if (t == AQ_TYPE_AQ2 || t == AQ_TYPE_AQ2S8) {
            memset(qs, 0, 32);
            for (int i = 0; i < 128; ++i) {
                qs[i >> 2] |= (uint8_t)((best_codes[i] & 3) << ((i & 3) * 2));
            }
        } else if (t == AQ_TYPE_AQ3 || t == AQ_TYPE_AQ3S8) {
            memset(qs, 0, 48);
            uint8_t * hi = qs + 32;
            for (int i = 0; i < 128; ++i) {
                int c = best_codes[i];
                qs[i >> 2] |= (uint8_t)((c & 3) << ((i & 3) * 2));
                if (c & 4) hi[i >> 3] |= (uint8_t)(1u << (i & 7));
            }
        } else if (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) {
            memset(qs, 0, 16);
            for (int i = 0; i < 32; ++i) {
                qs[i >> 1] |= (uint8_t)((best_codes[i] & 15) << ((i & 1) * 4));
            }
        } else if (t == AQ_TYPE_AQ5) {
            memset(qs, 0, 80);
            uint8_t * hi = qs + 64;
            for (int i = 0; i < 128; ++i) {
                int c = best_codes[i];
                qs[i >> 1] |= (uint8_t)((c & 15) << ((i & 1) * 4));
                if (c & 16) hi[i >> 3] |= (uint8_t)(1u << (i & 7));
            }
        }
    }
}

void aq_quantize_row(enum aq_type t, const float * x, void * dst, int64_t k) {
    aq_quantize_row_imatrix(t, x, dst, k, NULL);
}

void aq_dequantize_row(enum aq_type t, const void * src, float * y, int64_t k) {
    if (t == AQ_TYPE_AQ2T) {
        int64_t nb_t = k / 128;
        for (int64_t b = 0; b < nb_t; ++b) {
            const block_aq2 * bx = (const block_aq2 *)((const uint8_t *)src + (size_t)b * sizeof(block_aq2));
            float * yb = y + b * 128;
            float d0 = aq_fp16_to_fp32(bx->d);
            int st = 0;
            for (int g = 0; g < 8; ++g) {
                uint8_t sq = (bx->sub[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                float e = d0 * AQ_SUB16[sq];
                for (int j = 0; j < 16; ++j) {
                    int idx = g * 16 + j;
                    int code = (bx->qs[idx >> 2] >> ((idx & 3) * 2)) & 3;
                    int b0 = code & 1;
                    int b1 = code >> 1;
                    int coset = aq_tcq_coset(st, b0);
                    yb[idx] = e * AQ_BOOK_N3[coset + b1 * 4];
                    st = ((st << 1) | b0) & 7;
                }
            }
            aq_fwht_128(yb);
        }
        return;
    }

    if (t == AQ_TYPE_AQ2H || t == AQ_TYPE_AQ2S8H) {
        enum aq_type base_t = (t == AQ_TYPE_AQ2H) ? AQ_TYPE_AQ2 : AQ_TYPE_AQ2S8;
        aq_dequantize_row(base_t, src, y, k);
        int64_t nb_h = k / 128;
        for (int64_t b = 0; b < nb_h; ++b) aq_fwht_128(y + b * 128);
        return;
    }
    int qk = aq_block_size(t);
    int gsize = (t == AQ_TYPE_AQ2S8 || t == AQ_TYPE_AQ3S8 || t == AQ_TYPE_AQ4S8) ? 8 : 16;
    size_t ts = aq_type_size(t);
    int64_t nb = k / qk;

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t * raw = (const uint8_t *)src + (size_t)b * ts;
        float * yb = y + b * qk;
        uint16_t d16;
        memcpy(&d16, raw, 2);
        float d = aq_fp16_to_fp32(d16);
        const uint8_t * sub = raw + 2;
        int ng = qk / gsize;
        const uint8_t * qs = sub + ((ng + 1) / 2);

        float eff[16];
        for (int g = 0; g < ng; ++g) {
            uint8_t sq = (sub[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
            eff[g] = d * AQ_SUB16[sq];
        }

        if (t == AQ_TYPE_AQ1) {
            const block_aq1 * bx = (const block_aq1 *)raw;
            float d0 = aq_fp16_to_fp32(bx->d);
            float m0 = aq_fp16_to_fp32(bx->m);
            for (int g = 0; g < 8; ++g) {
                uint8_t sq = (bx->sub[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                float e = d0 * AQ_SUB16[sq];
                for (int j = 0; j < 16; ++j) {
                    int i = g * 16 + j;
                    int c = (bx->qs[i >> 3] >> (i & 7)) & 1;
                    yb[i] = m0 + e * AQ_BOOK_N1[c];
                }
            }
        } else if (t == AQ_TYPE_AQ2S8) {
            const block_aq2s8 * bx = (const block_aq2s8 *)raw;
            float d0 = aq_fp16_to_fp32(bx->d);
            float dm0 = aq_fp16_to_fp32(bx->dmin);
            for (int g = 0; g < 8; ++g) {
                uint8_t sq = (bx->scales[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                uint8_t mq = (bx->mins[g >> 1]   >> ((g & 1) * 4)) & 0x0Fu;
                float es = d0  * ((float)sq * (1.0f / 15.0f));
                float em = dm0 * ((float)mq * (1.0f / 15.0f));
                for (int j = 0; j < 16; ++j) {
                    int i = g * 16 + j;
                    int c = (bx->qs[i >> 2] >> ((i & 3) * 2)) & 3;
                    yb[i] = es * (float)c - em;
                }
            }
        } else if (t == AQ_TYPE_AQ3S8) {
            const block_aq3s8 * bx = (const block_aq3s8 *)raw;
            float d0 = aq_fp16_to_fp32(bx->d);
            float dm0 = aq_fp16_to_fp32(bx->dmin);
            const uint8_t * hi = bx->qs + 32;
            for (int g = 0; g < 8; ++g) {
                uint8_t sq = (bx->scales[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                uint8_t mq = (bx->mins[g >> 1]   >> ((g & 1) * 4)) & 0x0Fu;
                float es = d0  * ((float)sq * (1.0f / 15.0f));
                float em = dm0 * ((float)mq * (1.0f / 15.0f));
                for (int j = 0; j < 16; ++j) {
                    int i = g * 16 + j;
                    int lo2 = (bx->qs[i >> 2] >> ((i & 3) * 2)) & 3;
                    int hb  = (hi[i >> 3] >> (i & 7)) & 1;
                    int c = lo2 | (hb << 2);
                    yb[i] = es * (float)c - em;
                }
            }
        } else if (t == AQ_TYPE_AQ2) {
            for (int i = 0; i < 128; ++i) {
                int c = (qs[i >> 2] >> ((i & 3) * 2)) & 3;
                yb[i] = eff[i / gsize] * AQ_BOOK_N2[c];
            }
        } else if (t == AQ_TYPE_AQ3 || t == AQ_TYPE_AQ3S8) {
            const uint8_t * hi = qs + 32;
            for (int i = 0; i < 128; ++i) {
                int lo = (qs[i >> 2] >> ((i & 3) * 2)) & 3;
                int b2 = (hi[i >> 3] >> (i & 7)) & 1;
                yb[i] = eff[i / gsize] * AQ_BOOK_N3[lo | (b2 << 2)];
            }
        } else if (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) {
            for (int i = 0; i < 32; ++i) {
                int c = (qs[i >> 1] >> ((i & 1) * 4)) & 15;
                yb[i] = eff[i / gsize] * AQ_BOOK_N4[c];
            }
        } else if (t == AQ_TYPE_AQ5) {
            const uint8_t * hi = qs + 64;
            for (int i = 0; i < 128; ++i) {
                int lo = (qs[i >> 1] >> ((i & 1) * 4)) & 15;
                int b4 = (hi[i >> 3] >> (i & 7)) & 1;
                yb[i] = eff[i / gsize] * aq_book_val(AQ_TYPE_AQ5, lo | (b4 << 4));
            }
        }
    }
}

float aq_vec_dot_f32(enum aq_type t, int n, const void * vx, const float * vy) {
    float tmp[128];
    int qk = aq_block_size(t);
    size_t ts = aq_type_size(t);
    int nb = n / qk;
    double sum = 0.0;
    for (int b = 0; b < nb; ++b) {
        aq_dequantize_row(t, (const uint8_t *)vx + (size_t)b * ts, tmp, qk);
        const float * yb = vy + b * qk;
        for (int i = 0; i < qk; ++i) {
            sum += (double)tmp[i] * (double)yb[i];
        }
    }
    return (float)sum;
}

void aq_quantize_q8_0(const float * x, aq_block_q8_0 * dst, int64_t k) {
    int64_t nb = k / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = aq_fp32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            int q = (int)lrintf(xb[j] * id);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            dst[b].qs[j] = (int8_t)q;
        }
    }
}

void aq_vec_dot_q8_0(enum aq_type t, int n, float * s, const void * vx, const void * vy) {
    if (t == AQ_TYPE_AQ2T) {
        int nb_t = n / 128;
        const aq_block_q8_0 * yq = (const aq_block_q8_0 *)vy;
        const uint8_t * px = (const uint8_t *)vx;
        double total = 0.0;
        float wrot[128], xrot[128];
        for (int b = 0; b < nb_t; ++b) {
            const block_aq2 * bx = (const block_aq2 *)(px + (size_t)b * sizeof(block_aq2));
            float d0 = aq_fp16_to_fp32(bx->d);
            int st = 0;
            for (int g = 0; g < 8; ++g) {
                uint8_t sq = (bx->sub[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                float e = d0 * AQ_SUB16[sq];
                for (int j = 0; j < 16; ++j) {
                    int idx = g * 16 + j;
                    int code = (bx->qs[idx >> 2] >> ((idx & 3) * 2)) & 3;
                    int b0 = code & 1;
                    int coset = aq_tcq_coset(st, b0);
                    wrot[idx] = e * AQ_BOOK_N3[coset + (code >> 1) * 4];
                    st = ((st << 1) | b0) & 7;
                }
            }
            for (int q = 0; q < 4; ++q) {
                const aq_block_q8_0 * yqb = &yq[b * 4 + q];
                float dy = aq_fp16_to_fp32(yqb->d);
                for (int j = 0; j < 32; ++j) xrot[q * 32 + j] = dy * (float)yqb->qs[j];
            }
            aq_fwht_128(xrot);
            double bsum = 0.0;
            for (int i = 0; i < 128; ++i) bsum += (double)wrot[i] * (double)xrot[i];
            total += bsum;
        }
        *s = (float)total;
        return;
    }

    if (t == AQ_TYPE_AQ2H || t == AQ_TYPE_AQ2S8H) {
        enum aq_type base_t = (t == AQ_TYPE_AQ2H) ? AQ_TYPE_AQ2 : AQ_TYPE_AQ2S8;
        size_t ts_h = aq_type_size(base_t);
        int nb_h = n / 128;
        const aq_block_q8_0 * yq = (const aq_block_q8_0 *)vy;
        const uint8_t * px = (const uint8_t *)vx;
        double total = 0.0;
        float wrot[128], xrot[128];
        for (int b = 0; b < nb_h; ++b) {
            aq_dequantize_row(base_t, px + (size_t)b * ts_h, wrot, 128);
            for (int q = 0; q < 4; ++q) {
                const aq_block_q8_0 * yqb = &yq[b * 4 + q];
                float dy = aq_fp16_to_fp32(yqb->d);
                for (int j = 0; j < 32; ++j) xrot[q * 32 + j] = dy * (float)yqb->qs[j];
            }
            aq_fwht_128(xrot);
            double bsum = 0.0;
            for (int i = 0; i < 128; ++i) bsum += (double)wrot[i] * (double)xrot[i];
            total += bsum;
        }
        *s = (float)total;
        return;
    }
    int qk = aq_block_size(t);
    int gsize = (t == AQ_TYPE_AQ2S8 || t == AQ_TYPE_AQ3S8 || t == AQ_TYPE_AQ4S8) ? 8 : 16;
    size_t ts = aq_type_size(t);
    int nb = n / qk;
    int ng = qk / gsize;
    const aq_block_q8_0 * y = (const aq_block_q8_0 *)vy;
    const uint8_t * px = (const uint8_t *)vx;
    float sum = 0.0f;

    if (t == AQ_TYPE_AQ1) {
        for (int b = 0; b < nb; ++b) {
            const block_aq1 * bx = (const block_aq1 *)(px + (size_t)b * sizeof(block_aq1));
            float d0 = aq_fp16_to_fp32(bx->d);
            float m0 = aq_fp16_to_fp32(bx->m);
            const aq_block_q8_0 * yq0 = &y[b * 4];
            float dy[4] = {
                aq_fp16_to_fp32(yq0[0].d), aq_fp16_to_fp32(yq0[1].d),
                aq_fp16_to_fp32(yq0[2].d), aq_fp16_to_fp32(yq0[3].d),
            };
            for (int g = 0; g < 8; ++g) {
                uint8_t sq = (bx->sub[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                float e = d0 * AQ_SUB16[sq];
                const int8_t * q8 = yq0[g >> 1].qs + ((g & 1) * 16);
                int sum_sq = 0;
                int sum_q  = 0;
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int8_t * a = q8 + k4 * 4;
                    int a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
                    int s01_nn = -a0 - a1, s01_pn = a0 - a1, s01_np = -a0 + a1, s01_pp = a0 + a1;
                    int s23_nn = -a2 - a3, s23_pn = a2 - a3, s23_np = -a2 + a3, s23_pp = a2 + a3;
                    int lut[16] = {
                        s01_nn + s23_nn, s01_pn + s23_nn, s01_np + s23_nn, s01_pp + s23_nn,
                        s01_nn + s23_pn, s01_pn + s23_pn, s01_np + s23_pn, s01_pp + s23_pn,
                        s01_nn + s23_np, s01_pn + s23_np, s01_np + s23_np, s01_pp + s23_np,
                        s01_nn + s23_pp, s01_pn + s23_pp, s01_np + s23_pp, s01_pp + s23_pp,
                    };
                    int nib = (bx->qs[g * 2 + (k4 >> 1)] >> ((k4 & 1) * 4)) & 0x0Fu;
                    sum_sq += lut[nib];
                    sum_q  += lut[15];
                }
                sum += dy[g >> 1] * (m0 * (float)sum_q + e * (float)sum_sq);
            }
        }
        *s = sum;
        return;
    }
    if (t == AQ_TYPE_AQ2S8) {
        for (int b = 0; b < nb; ++b) {
            const block_aq2s8 * bx = (const block_aq2s8 *)(px + (size_t)b * sizeof(block_aq2s8));
            float d0 = aq_fp16_to_fp32(bx->d);
            float dm0 = aq_fp16_to_fp32(bx->dmin);
            const aq_block_q8_0 * yq0 = &y[b * 4];
            float dy[4] = {
                aq_fp16_to_fp32(yq0[0].d), aq_fp16_to_fp32(yq0[1].d),
                aq_fp16_to_fp32(yq0[2].d), aq_fp16_to_fp32(yq0[3].d),
            };
            for (int g = 0; g < 8; ++g) {
                uint8_t sq = (bx->scales[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                uint8_t mq = (bx->mins[g >> 1]   >> ((g & 1) * 4)) & 0x0Fu;
                float es = d0 * ((float)sq * (1.0f / 15.0f));
                float em = dm0 * ((float)mq * (1.0f / 15.0f));
                int q8_idx = g >> 1;
                const int8_t * q8 = yq0[q8_idx].qs + ((g & 1) * 16);
                int sum_cq = 0, sum_q = 0;
                const uint8_t * qsp = bx->qs + g * 4;
                for (int j = 0; j < 4; ++j) {
                    uint8_t p4 = qsp[j];
                    int8_t y0 = q8[j * 4 + 0], y1 = q8[j * 4 + 1], y2 = q8[j * 4 + 2], y3 = q8[j * 4 + 3];
                    sum_cq += (p4 & 3) * y0 + ((p4 >> 2) & 3) * y1 + ((p4 >> 4) & 3) * y2 + ((p4 >> 6) & 3) * y3;
                    sum_q  += y0 + y1 + y2 + y3;
                }
                sum += dy[q8_idx] * (es * (float)sum_cq - em * (float)sum_q);
            }
        }
        *s = sum;
        return;
    }
    if (t == AQ_TYPE_AQ2) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t * raw = px + (size_t)b * ts;
            uint16_t d16; memcpy(&d16, raw, 2);
            float d = aq_fp16_to_fp32(d16);
            const uint8_t * sub = raw + 2;
            const uint8_t * qs = sub + ((ng + 1) / 2);
            const aq_block_q8_0 * yq0 = &y[b * 4];
            float dy[4] = {
                aq_fp16_to_fp32(yq0[0].d), aq_fp16_to_fp32(yq0[1].d),
                aq_fp16_to_fp32(yq0[2].d), aq_fp16_to_fp32(yq0[3].d),
            };
            for (int g = 0; g < ng; ++g) {
                uint8_t sq = (sub[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                float eff = d * AQ_SUB16[sq];
                int base = g * gsize;
                int q8_idx = base >> 5;
                int q8_off = base & 31;
                const int8_t * q8 = yq0[q8_idx].qs + q8_off;
                float gsum = 0.0f;
                for (int j = 0; j < gsize; ++j) {
                    int idx = base + j;
                    int c = (qs[idx >> 2] >> ((idx & 3) * 2)) & 3;
                    gsum += AQ_BOOK_N2[c] * (float)q8[j];
                }
                sum += eff * dy[q8_idx] * gsum;
            }
        }
        *s = sum;
        return;
    }

    if (t == AQ_TYPE_AQ3S8) {
        for (int b = 0; b < nb; ++b) {
            const block_aq3s8 * bx = (const block_aq3s8 *)(px + (size_t)b * sizeof(block_aq3s8));
            float d0 = aq_fp16_to_fp32(bx->d);
            float dm0 = aq_fp16_to_fp32(bx->dmin);
            const uint8_t * hi = bx->qs + 32;
            const aq_block_q8_0 * yq0 = &y[b * 4];
            float dy[4] = {
                aq_fp16_to_fp32(yq0[0].d), aq_fp16_to_fp32(yq0[1].d),
                aq_fp16_to_fp32(yq0[2].d), aq_fp16_to_fp32(yq0[3].d),
            };
            for (int g = 0; g < 8; ++g) {
                uint8_t sq = (bx->scales[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                uint8_t mq = (bx->mins[g >> 1]   >> ((g & 1) * 4)) & 0x0Fu;
                float es = d0  * ((float)sq * (1.0f / 15.0f));
                float em = dm0 * ((float)mq * (1.0f / 15.0f));
                int q8_idx = g >> 1;
                const int8_t * q8 = yq0[q8_idx].qs + ((g & 1) * 16);
                int sum_cq = 0, sum_q = 0;
                for (int j = 0; j < 16; ++j) {
                    int idx = g * 16 + j;
                    int lo2 = (bx->qs[idx >> 2] >> ((idx & 3) * 2)) & 3;
                    int hb  = (hi[idx >> 3] >> (idx & 7)) & 1;
                    int c = lo2 | (hb << 2);
                    int yv = q8[j];
                    sum_cq += c * yv;
                    sum_q  += yv;
                }
                sum += dy[q8_idx] * (es * (float)sum_cq - em * (float)sum_q);
            }
        }
        *s = sum;
        return;
    }
    if (t == AQ_TYPE_AQ3) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t * raw = px + (size_t)b * ts;
            uint16_t d16; memcpy(&d16, raw, 2);
            float d = aq_fp16_to_fp32(d16);
            const uint8_t * sub = raw + 2;
            const uint8_t * qs = sub + ((ng + 1) / 2);
            const uint8_t * hi = qs + 32;
            const aq_block_q8_0 * yq0 = &y[b * 4];
            float dy[4] = {
                aq_fp16_to_fp32(yq0[0].d), aq_fp16_to_fp32(yq0[1].d),
                aq_fp16_to_fp32(yq0[2].d), aq_fp16_to_fp32(yq0[3].d),
            };
            for (int g = 0; g < ng; ++g) {
                uint8_t sq = (sub[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                float eff = d * AQ_SUB16[sq];
                int base = g * gsize;
                int q8_idx = base >> 5;
                int q8_off = base & 31;
                const int8_t * q8 = yq0[q8_idx].qs + q8_off;
                float gsum = 0.0f;
                for (int j = 0; j < gsize; ++j) {
                    int idx = base + j;
                    int lo2 = (qs[idx >> 2] >> ((idx & 3) * 2)) & 3;
                    int hb  = (hi[idx >> 3] >> (idx & 7)) & 1;
                    gsum += AQ_BOOK_N3[lo2 | (hb << 2)] * (float)q8[j];
                }
                sum += eff * dy[q8_idx] * gsum;
            }
        }
        *s = sum;
        return;
    }
    if (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t * raw = px + (size_t)b * ts;
            uint16_t d16; memcpy(&d16, raw, 2);
            float d = aq_fp16_to_fp32(d16);
            const uint8_t * sub = raw + 2;
            const uint8_t * qs = sub + ((ng + 1) / 2);
            float dy = aq_fp16_to_fp32(y[b].d);
            for (int g = 0; g < ng; ++g) {
                uint8_t sq = (sub[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                float eff = d * AQ_SUB16[sq];
                int base = g * gsize;
                const int8_t * q8 = y[b].qs + base;
                float gsum = 0.0f;
                for (int j = 0; j < gsize; ++j) {
                    int idx = base + j;
                    int c = (qs[idx >> 1] >> ((idx & 1) * 4)) & 15;
                    gsum += AQ_BOOK_N4[c] * (float)q8[j];
                }
                sum += eff * dy * gsum;
            }
        }
        *s = sum;
        return;
    }
    if (t == AQ_TYPE_AQ5) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t * raw = px + (size_t)b * ts;
            uint16_t d16; memcpy(&d16, raw, 2);
            float d = aq_fp16_to_fp32(d16);
            const uint8_t * sub = raw + 2;
            const uint8_t * qs = sub + 4;
            const uint8_t * hi = qs + 64;
            const aq_block_q8_0 * yq0 = &y[b * 4];
            float dy[4] = {
                aq_fp16_to_fp32(yq0[0].d), aq_fp16_to_fp32(yq0[1].d),
                aq_fp16_to_fp32(yq0[2].d), aq_fp16_to_fp32(yq0[3].d),
            };
            for (int g = 0; g < 8; ++g) {
                uint8_t sq = (sub[g >> 1] >> ((g & 1) * 4)) & 0x0Fu;
                float eff = d * AQ_SUB16[sq];
                int base = g * 16;
                int q8_idx = base >> 5;
                int q8_off = base & 31;
                const int8_t * q8 = yq0[q8_idx].qs + q8_off;
                float gsum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    int idx = base + j;
                    int lo4 = (qs[idx >> 1] >> ((idx & 1) * 4)) & 15;
                    int hb  = (hi[idx >> 3] >> (idx & 7)) & 1;
                    int c = lo4 | (hb << 4);
                    float qv = (2.0f * (float)c - 31.0f) * (1.0f / 31.0f);
                    gsum += qv * (float)q8[j];
                }
                sum += eff * dy[q8_idx] * gsum;
            }
        }
        *s = sum;
        return;
    }

    float tmp[128];
    int q8_per_blk = qk / 32;
    for (int b = 0; b < nb; ++b) {
        aq_dequantize_row(t, px + (size_t)b * ts, tmp, qk);
        for (int q = 0; q < q8_per_blk; ++q) {
            const aq_block_q8_0 * yq = &y[b * q8_per_blk + q];
            float dy = aq_fp16_to_fp32(yq->d);
            float bsum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                bsum += tmp[q * 32 + j] * (float)yq->qs[j];
            }
            sum += dy * bsum;
        }
    }
    *s = sum;
}
