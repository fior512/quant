// verbatim from llama.cpp master (ggml/src/ggml-common.h, ggml-impl.h, ggml-quants.c)
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define QK_NVFP4 64
#define QK_NVFP4_SUB 16
typedef struct {
  uint8_t
      d[QK_NVFP4 /
        QK_NVFP4_SUB];  // UE4M3 scales (4 bytes, one per 16-element sub-block)
  uint8_t qs[QK_NVFP4 / 2];  // packed 4-bit E2M1 values (32 bytes)
} block_nvfp4;

// e2m1 values (doubled), shared by MXFP4 and NVFP4
static const int8_t kvalues_mxfp4[16] = {
    0,
    1,
    2,
    3,
    4,
    6,
    8,
    12,
    0,
    -1,
    -2,
    -3,
    -4,
    -6,
    -8,
    -12,
};

static inline float ggml_ue4m3_to_fp32(uint8_t x) {
  if (x == 0 || x == 0x7F) {
    return 0.0f;
  }
  int exp = (x >> 3) & 0xF;
  int man = x & 0x7;
  float raw;
  if (exp == 0) {
    raw = ldexpf((float)man, -9);
  } else {
    raw = ldexpf(1.0f + (float)man / 8.0f, exp - 7);
  }
  return raw * 0.5f;
}

static inline uint8_t ggml_fp32_to_ue4m3(float x) {
  if (!(x > 0.0f)) {
    return 0;
  }
  if (x > 448.0f) {
    x = 448.0f;
  }
  uint32_t bits;
  memcpy(&bits, &x, 4);
  int fp32_exp = ((bits >> 23) & 0xFF) - 127;
  int fp32_man = (bits >> 20) & 0x7;
  int ue4m3_exp = fp32_exp + 7;
  if (ue4m3_exp <= 0) {
    // subnormal: value = man * 2^-9, man = round(x * 2^9)
    int man = (int)(x * 512.0f + 0.5f);
    if (man > 7) {
      man = 7;
    }
    if (man < 1) {
      return 0;
    }
    return (uint8_t)man;
  }
  if (ue4m3_exp >= 15) {
    return 0x7E;
  }
  int round_bit = (bits >> 19) & 1;
  int ue4m3_man = fp32_man + round_bit;
  if (ue4m3_man > 7) {
    ue4m3_man = 0;
    ue4m3_exp++;
    if (ue4m3_exp >= 15) {
      return 0x7E;
    }
  }
  return (uint8_t)((ue4m3_exp << 3) | ue4m3_man);
}

static inline int best_index_mxfp4(float x, float e) {
  int best_index = 0;
  float best_err = fabsf(kvalues_mxfp4[0] * e - x);
  for (int i = 1; i < 16; i++) {
    float err = fabsf(kvalues_mxfp4[i] * e - x);
    if (err < best_err) {
      best_index = i;
      best_err = err;
    }
  }
  return best_index;
}

void quantize_row_nvfp4_ref(const float *restrict x, block_nvfp4 *restrict y,
                            int64_t k) {
  static const int qk = QK_NVFP4;
  static const int qk_sub = QK_NVFP4_SUB;
  static const int n_sub = QK_NVFP4 / QK_NVFP4_SUB;

  assert(k % qk == 0);

  const int nb = k / qk;

  for (int i = 0; i < nb; i++) {
    for (int s = 0; s < n_sub; s++) {
      const float *xb = x + i * qk + s * qk_sub;

      float amax = 0.0f;
      for (int j = 0; j < qk_sub; j++) {
        if (amax < fabsf(xb[j])) {
          amax = fabsf(xb[j]);
        }
      }

      // UE4M3 scale: amax / 6.0 maps the max E2M1 value (6.0) to amax
      const uint8_t ue = ggml_fp32_to_ue4m3(amax / 6.0f);
      y[i].d[s] = ue;
      const float d = ggml_ue4m3_to_fp32(ue);

      for (int j = 0; j < qk_sub / 2; ++j) {
        const uint8_t x0 = best_index_mxfp4(xb[0 + j], d);
        const uint8_t x1 = best_index_mxfp4(xb[qk_sub / 2 + j], d);

        y[i].qs[s * (qk_sub / 2) + j] = x0 | (x1 << 4);
      }
    }
  }
}
