// model_infer.h - int8 MLP inference for the motor fault monitor.
// Same arithmetic as q_forward() in train.py:
//   standardize -> quantize to int8 -> int8 x int8 dot products in int32
//   -> rescale to float, add bias, ReLU -> ... -> softmax.
#pragma once
#include <math.h>
#include <stdint.h>
#include "model_weights.h"

static inline int8_t model_q8(float v, float s) {
  float r = roundf(v / s);
  if (r > 127.f) r = 127.f;
  if (r < -127.f) r = -127.f;
  return (int8_t)r;
}

// One dense layer: in[n_in] (float) -> out[n_out] (float)
static inline void model_dense(const float *in, int n_in, float *out, int n_out,
                               const int8_t *W, const float *b, float sx, float sw,
                               int relu) {
  int8_t qin[MODEL_N_H1 > MODEL_N_IN ? MODEL_N_H1 : MODEL_N_IN];
  for (int i = 0; i < n_in; i++) qin[i] = model_q8(in[i], sx);
  const float scale = sx * sw;
  for (int o = 0; o < n_out; o++) {
    const int8_t *w = W + o * n_in;          // weights stored [out][in]
    int32_t acc = 0;
    for (int i = 0; i < n_in; i++) acc += (int32_t)w[i] * (int32_t)qin[i];
    float v = (float)acc * scale + b[o];
    out[o] = (relu && v < 0.f) ? 0.f : v;
  }
}

// x: raw features in MODEL input order. p: class probabilities (sum to 1).
static inline void model_predict(const float *x, float *p) {
  float z[MODEL_N_IN], h1[MODEL_N_H1], h2[MODEL_N_H2], lg[MODEL_N_OUT];
  for (int i = 0; i < MODEL_N_IN; i++) z[i] = (x[i] - MODEL_MU[i]) / MODEL_SD[i];
  model_dense(z, MODEL_N_IN, h1, MODEL_N_H1, MODEL_W0, MODEL_B0, MODEL_SX[0], MODEL_SW[0], 1);
  model_dense(h1, MODEL_N_H1, h2, MODEL_N_H2, MODEL_W1, MODEL_B1, MODEL_SX[1], MODEL_SW[1], 1);
  model_dense(h2, MODEL_N_H2, lg, MODEL_N_OUT, MODEL_W2, MODEL_B2, MODEL_SX[2], MODEL_SW[2], 0);
  float mx = lg[0];
  for (int k = 1; k < MODEL_N_OUT; k++) if (lg[k] > mx) mx = lg[k];
  float s = 0.f;
  for (int k = 0; k < MODEL_N_OUT; k++) { p[k] = expf(lg[k] - mx); s += p[k]; }
  for (int k = 0; k < MODEL_N_OUT; k++) p[k] /= s;
}
