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

int aq_block_size(enum aq_type t) {
    return (t == AQ_TYPE_AQ4 || t == AQ_TYPE_AQ4S8) ? 32 : 128;
}

size_t aq_type_size(enum aq_type t) {
    switch (t) {
        case AQ_TYPE_AQ1:   return sizeof(block_aq1);
        case AQ_TYPE_AQ2:   return sizeof(block_aq2);
        case AQ_TYPE_AQ2S8: return sizeof(block_aq2s8);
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
        case AQ_TYPE_AQ2:   return "aq2";
        case AQ_TYPE_AQ2S8: return "aq2s8";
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
    enum aq_type t, int qk, int gsize, int ng,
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
                float imp = wb ? wb[idx] : 1.0f;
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

static double aq_fit_and_eval(
    enum aq_type t, int qk, int gsize, int ng,
    const float * xb, const float * wb,
    const float * opt_scale, const int * codes,
    uint16_t * out_d16, uint8_t * out_sq
) {
    float d = 0.0f;
    for (int g = 0; g < ng; ++g) {
        if (opt_scale[g] > d) d = opt_scale[g];
    }
    uint16_t base_d16 = aq_fp32_to_fp16(d);
    uint16_t best_d16 = base_d16;
    uint8_t tmp_sq[16];
    double best_err = aq_eval_for_d16(t, qk, gsize, ng, xb, wb, opt_scale, codes, base_d16, out_sq);

    // Fine-tune shared FP16 super-scale (+-2 ULPs) under exact export error
    if ((base_d16 & 0x7FFFu) > 2) {
        for (int delta = -2; delta <= 2; ++delta) {
            if (delta == 0) continue;
            uint16_t cand_d16 = (uint16_t)((int)base_d16 + delta);
            if ((cand_d16 & 0x7C00u) == 0x7C00u) continue;
            double err = aq_eval_for_d16(t, qk, gsize, ng, xb, wb, opt_scale, codes, cand_d16, tmp_sq);
            if (err < best_err) {
                best_err = err;
                best_d16 = cand_d16;
                for (int g = 0; g < ng; ++g) out_sq[g] = tmp_sq[g];
            }
        }
    }

    *out_d16 = best_d16;
    return best_err;
}

// JointQ-style clip-optimize + best-response +-1 local search + GSQ exact-FP16-export accept guard
void aq_quantize_row_imatrix(enum aq_type t, const float * x, void * dst, int64_t k, const float * imatrix) {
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
        const float * wb = imatrix ? (imatrix + b * qk) : NULL;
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
            uint8_t sq[16];
            float eff[16];
            for (int g = 0; g < ng; ++g) {
                int q = (df > 0.0f) ? ((int)ceilf((opt_scale[g] / df) * 16.0f) - 1) : 0;
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                sq[g] = (uint8_t)q;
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
                        float imp = wb ? wb[idx] : 1.0f;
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
                    sq[g] = (uint8_t)q;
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
            double err = aq_fit_and_eval(t, qk, gsize, ng, xb, wb, opt_scale, codes, &cand_d16, cand_sq);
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
                    float imp = wb ? wb[idx] : 1.0f;
                    float qv = aq_book_val(t, codes[idx]);
                    num += (double)imp * (double)xb[idx] * (double)qv;
                    den += (double)imp * (double)qv * (double)qv;
                }
                for (int sweep = 0; sweep < 2; ++sweep) {
                    int changed = 0;
                    for (int j = 0; j < gsize; ++j) {
                        int idx = g * gsize + j;
                        int c0 = codes[idx];
                        float imp = wb ? wb[idx] : 1.0f;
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

            err = aq_fit_and_eval(t, qk, gsize, ng, xb, wb, opt_scale, codes, &cand_d16, cand_sq);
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
                    double diff_err = aq_fit_and_eval(t, qk, gsize, ng, xb, wb, opt_scale, diff_codes, &diff_d16, diff_sq);
                    if (diff_err < best_err) {
                        best_err = diff_err;
                        best_d16 = diff_d16;
                        memcpy(best_sq, diff_sq, (size_t)ng);
                        memcpy(best_codes, diff_codes, (size_t)qk * sizeof(int));
                    }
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
                    float imp = wb ? wb[idx] : 1.0f;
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
            for (int i = 0; i < 128; ++i) {
                int c = (qs[i >> 3] >> (i & 7)) & 1;
                yb[i] = eff[i / gsize] * AQ_BOOK_N1[c];
            }
        } else if (t == AQ_TYPE_AQ2 || t == AQ_TYPE_AQ2S8) {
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
    float tmp[128];
    int qk = aq_block_size(t);
    size_t ts = aq_type_size(t);
    int nb = n / qk;
    int q8_per_blk = qk / 32;
    const aq_block_q8_0 * y = (const aq_block_q8_0 *)vy;
    double sum = 0.0;
    for (int b = 0; b < nb; ++b) {
        aq_dequantize_row(t, (const uint8_t *)vx + (size_t)b * ts, tmp, qk);
        for (int q = 0; q < q8_per_blk; ++q) {
            const aq_block_q8_0 * yq = &y[b * q8_per_blk + q];
            float dy = aq_fp16_to_fp32(yq->d);
            float bsum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                bsum += tmp[q * 32 + j] * (float)yq->qs[j];
            }
            sum += (double)dy * (double)bsum;
        }
    }
    *s = (float)sum;
}
