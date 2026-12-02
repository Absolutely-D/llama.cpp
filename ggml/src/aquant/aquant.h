#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  define AQ_API
#elif defined(__GNUC__) || defined(__clang__)
#  define AQ_API __attribute__((visibility("default")))
#else
#  define AQ_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// AQuant (AQ1..AQ5 + AQ2S8/AQ3S8/AQ4S8): self-contained block-quantized formats
// inspired by PXA's PXQN ladder (SUB16 per-16 / per-8 sub-scales + normal-quantile books).

enum aq_type {
    AQ_TYPE_AQ1   = 0, // 1-bit asymm,   QK=128, SUB16+m (24 B/blk -> 1.500 bpw)
    AQ_TYPE_AQ2   = 1, // 2-bit N2 book, QK=128, SUB16 per 16 (38 B/blk -> 2.375 bpw)
    AQ_TYPE_AQ2S8 = 2, // 2-bit asymm,   QK=128, sc+mn per 16 (44 B/blk -> 2.750 bpw)
    AQ_TYPE_AQ3   = 3, // 3-bit N3 book, QK=128, SUB16 per 16 (54 B/blk -> 3.375 bpw)
    AQ_TYPE_AQ3S8 = 4, // 3-bit N3 book, QK=128, SUB16 per 8  (58 B/blk -> 3.625 bpw)
    AQ_TYPE_AQ4   = 5, // 4-bit N4 book, QK=32,  SUB16 per 16 (19 B/blk -> 4.750 bpw)
    AQ_TYPE_AQ4S8 = 6, // 4-bit N4 book, QK=32,  SUB16 per 8  (20 B/blk -> 5.000 bpw)
    AQ_TYPE_AQ5    = 7, // 5-bit uniform, QK=128, SUB16 per 16 (86 B/blk -> 5.375 bpw)
    AQ_TYPE_AQ2H   = 8, // 2-bit N2 + FWHT-128 (38 B/blk -> 2.375 bpw)
    AQ_TYPE_AQ2S8H = 9, // 2-bit asymm + FWHT-128 (44 B/blk -> 2.750 bpw)
    AQ_TYPE_AQ2T   = 10,// 2-bit 8-state TCQ + FWHT-128 (38 B/blk -> 2.375 bpw)
    AQ_TYPE_COUNT  = 11,
};

#pragma pack(push, 1)
typedef struct {
    uint16_t d;       // fp16 super-scale
    uint16_t m;       // fp16 signed block mean offset
    uint8_t  sub[4];  // 8 x 4-bit SUB16 nibbles (1 per 16 weights)
    uint8_t  qs[16];  // 128 x 1-bit signs {-1, +1}
} block_aq1;

typedef struct {
    uint16_t d;
    uint8_t  sub[4];
    uint8_t  qs[32];
} block_aq2;

typedef struct {
    uint16_t d;         // fp16 super-scale
    uint16_t dmin;      // fp16 super-min
    uint8_t  scales[4]; // 8 x 4-bit scale nibbles (1 per 16 weights, q/15)
    uint8_t  mins[4];   // 8 x 4-bit zero-min nibbles (1 per 16 weights, q/15)
    uint8_t  qs[32];    // 128 x 2-bit unsigned codes {0,1,2,3}
} block_aq2s8;

typedef struct {
    uint16_t d;
    uint8_t  sub[4];
    uint8_t  qs[48];  // 128 x 3-bit codes (32 B low-2 + 16 B high-1)
} block_aq3;

typedef struct {
    uint16_t d;         // fp16 super-scale
    uint16_t dmin;      // fp16 super-min
    uint8_t  scales[4]; // 8 x 4-bit scale nibbles (1 per 16 weights, q/15)
    uint8_t  mins[4];   // 8 x 4-bit zero-min nibbles (1 per 16 weights, q/15)
    uint8_t  qs[48];    // 128 x 3-bit unsigned codes {0..7} (32 B low-2 + 16 B high-1)
} block_aq3s8;

typedef struct {
    uint16_t d;
    uint8_t  sub[1];
    uint8_t  qs[16];
} block_aq4;

typedef struct {
    uint16_t d;
    uint8_t  sub[2];
    uint8_t  qs[16];
} block_aq4s8;

typedef struct {
    uint16_t d;
    uint8_t  sub[4];
    uint8_t  qs[80];  // 128 x 5-bit codes (64 B low-4 + 16 B high-1)
} block_aq5;

// Matches ggml block_q8_0 layout for direct llama.cpp integration
typedef struct {
    uint16_t d;
    int8_t   qs[32];
} aq_block_q8_0;
#pragma pack(pop)

int          aq_block_size(enum aq_type t);
size_t       aq_type_size(enum aq_type t);
AQ_API const char * aq_type_name(enum aq_type t);

AQ_API void  aq_quantize_row(enum aq_type t, const float * x, void * dst, int64_t k);
AQ_API void  aq_quantize_row_imatrix(enum aq_type t, const float * x, void * dst, int64_t k, const float * imatrix);
AQ_API void  aq_dequantize_row(enum aq_type t, const void * src, float * y, int64_t k);
AQ_API float aq_vec_dot_f32(enum aq_type t, int n, const void * vx, const float * vy);
AQ_API void  aq_quantize_q8_0(const float * x, aq_block_q8_0 * dst, int64_t k);
AQ_API void  aq_vec_dot_q8_0(enum aq_type t, int n, float * s, const void * vx, const void * vy);

#ifdef __cplusplus
}
#endif
