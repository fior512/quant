// verbatim from llama.cpp master (ggml/src/ggml-common.h, ggml-impl.h, ggml-quants.c)
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define QK_MXFP4 32
typedef struct {
  uint8_t e;  // E8M0
  uint8_t qs[QK_MXFP4 / 2];
} block_mxfp4;

// e2m1 values (doubled), shared by MXFP4 and NVFP4
static const int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

// Equal to ggml_e8m0_to_fp32/2
static inline float ggml_e8m0_to_fp32_half(uint8_t x) {
  uint32_t bits;
  if (x < 2) {
    bits = 0x00200000 << x;  // 0x00200000 = 2^(-128), 0x00400000 = 2^(-127)
  } else {
    bits = (uint32_t)(x - 1) << 23;  // 2^(x-128)
  }
  float result;
  memcpy(&result, &bits, sizeof(float));
  return result;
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

void quantize_row_mxfp4_ref(const float *restrict x, block_mxfp4 *restrict y,
                            int64_t k) {
  static const int qk = QK_MXFP4;

  assert(k % qk == 0);

  const int nb = k / qk;

  for (int i = 0; i < nb; i++) {
    float amax = 0.0f;  // absolute max

    for (int j = 0; j < qk; j++) {
      const float v = x[i * qk + j];

      if (amax < fabsf(v)) {
        amax = fabsf(v);
      }
    }

    const uint8_t e = amax > 0.0f ? (uint8_t)(floorf(log2f(amax)) - 2 + 127) : 0;

    const float d = ggml_e8m0_to_fp32_half(e);

    y[i].e = e;

    for (int j = 0; j < qk / 2; ++j) {
      const uint8_t x0 = best_index_mxfp4(x[i * qk + 0 + j], d);
      const uint8_t x1 = best_index_mxfp4(x[i * qk + qk / 2 + j], d);

      y[i].qs[j] = x0;
      y[i].qs[j] |= x1 << 4;
    }
  }
}
