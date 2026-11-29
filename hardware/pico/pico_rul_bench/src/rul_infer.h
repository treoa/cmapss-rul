// Plain C inference for the three RUL models of Presentation 2 (XGBoost, LSTM, Transformer).
// Float32, no libraries, no optimisation tricks: each model is computed exactly as it was trained.
// The same file is compiled on the PC (to check it against Python) and on the Pico.
// Include the generated headers (data, xgb, lstm, trf) BEFORE this file.
#ifndef RUL_INFER_H
#define RUL_INFER_H
#include <math.h>
#include <stdint.h>

#define RUL_CAP 125.0f
static inline float rul_clip(float v) { return v < 0.0f ? 0.0f : (v > RUL_CAP ? RUL_CAP : v); }

// ------------------------------------------------------------------------------------------------ XGBoost
// Step 1: three features per sensor over the window (mean, spread, slope). Step 2: walk every tree.
static float xgb_feat[3 * DS_S];

static float xgb_predict(const float *x) {                 // x: DS_T rows of DS_S sensor values
  const float tc = (DS_T - 1) / 2.0f;
  float tt = 0.0f;
  for (int t = 0; t < DS_T; t++) tt += (t - tc) * (t - tc);
  for (int s = 0; s < DS_S; s++) {
    float sum = 0.0f;
    for (int t = 0; t < DS_T; t++) sum += x[t * DS_S + s];
    const float mean = sum / DS_T;
    float var = 0.0f, cov = 0.0f;
    for (int t = 0; t < DS_T; t++) {
      const float d = x[t * DS_S + s] - mean;
      var += d * d;
      cov += (t - tc) * d;
    }
    xgb_feat[s] = mean;
    xgb_feat[DS_S + s] = sqrtf(var / DS_T);
    xgb_feat[2 * DS_S + s] = cov / tt;
  }
  float out = XGB_BASE_SCORE;
  for (int k = 0; k < XGB_N_TREES; k++) {
    const uint32_t nb = XGB_NODE_BASE[k], lb = XGB_LEAF_BASE[k];
    int code = (XGB_NODE_BASE[k + 1] == nb) ? -1 : 0;        // a tree with no split is a single leaf
    while (code >= 0) {
      const uint32_t n = nb + (uint32_t)code;
      code = (xgb_feat[XGB_FEAT[n]] < XGB_THR[n]) ? XGB_LEFT[n] : XGB_RIGHT[n];
    }
    out += XGB_LEAF[lb + (uint32_t)(-code - 1)];
  }
  return rul_clip(out);
}

// ------------------------------------------------------------------------------------------------ LSTM
// 2 layers, read cycle by cycle. Gate order as in PyTorch: input, forget, cell, output.
static float lstm_h0[LSTM_H], lstm_c0[LSTM_H], lstm_h1[LSTM_H], lstm_c1[LSTM_H], lstm_g[4 * LSTM_H];
static inline float rul_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

static void lstm_cell(const float *in, int n_in, const float *w_ih, const float *w_hh, const float *b, float *h, float *c) {
  for (int r = 0; r < 4 * LSTM_H; r++) {
    float acc = b[r];
    const float *wi = w_ih + (uint32_t)r * n_in, *wh = w_hh + (uint32_t)r * LSTM_H;
    for (int j = 0; j < n_in; j++) acc += wi[j] * in[j];
    for (int j = 0; j < LSTM_H; j++) acc += wh[j] * h[j];
    lstm_g[r] = acc;
  }
  for (int j = 0; j < LSTM_H; j++) {
    const float ig = rul_sigmoid(lstm_g[j]), fg = rul_sigmoid(lstm_g[LSTM_H + j]);
    const float gg = tanhf(lstm_g[2 * LSTM_H + j]), og = rul_sigmoid(lstm_g[3 * LSTM_H + j]);
    c[j] = fg * c[j] + ig * gg;
    h[j] = og * tanhf(c[j]);
  }
}

static float lstm_predict(const float *x) {
  for (int j = 0; j < LSTM_H; j++) lstm_h0[j] = lstm_c0[j] = lstm_h1[j] = lstm_c1[j] = 0.0f;
  for (int t = 0; t < DS_T; t++) {
    lstm_cell(x + t * DS_S, DS_S, LSTM_W_IH0, LSTM_W_HH0, LSTM_B0, lstm_h0, lstm_c0);
    lstm_cell(lstm_h0, LSTM_H, LSTM_W_IH1, LSTM_W_HH1, LSTM_B1, lstm_h1, lstm_c1);
  }
  float out = LSTM_HEAD_B;
  for (int j = 0; j < LSTM_H; j++) out += LSTM_HEAD_W[j] * lstm_h1[j];
  return rul_clip(out * RUL_CAP);
}

// ------------------------------------------------------------------------------------------------ Transformer
// Linear embedding + learned positions, 2 pre-norm encoder layers with 4 heads, RUL read from the last cycle.
#define TRF_DH (TRF_D / TRF_HEADS)
static float trf_z[DS_T * TRF_D], trf_n[DS_T * TRF_D], trf_q[DS_T * TRF_D], trf_k[DS_T * TRF_D], trf_v[DS_T * TRF_D], trf_a[DS_T * TRF_D];
static float trf_p[DS_T], trf_ff[4 * TRF_D], trf_last[TRF_D];

static void trf_layernorm(const float *in, const float *g, const float *b, float *out) {
  float mean = 0.0f, var = 0.0f;
  for (int j = 0; j < TRF_D; j++) mean += in[j];
  mean /= TRF_D;
  for (int j = 0; j < TRF_D; j++) var += (in[j] - mean) * (in[j] - mean);
  const float inv = 1.0f / sqrtf(var / TRF_D + 1e-5f);
  for (int j = 0; j < TRF_D; j++) out[j] = (in[j] - mean) * inv * g[j] + b[j];
}

static void trf_layer(const float *n1g, const float *n1b, const float *qkv_w, const float *qkv_b, const float *out_w, const float *out_b,
                      const float *n2g, const float *n2b, const float *ff1_w, const float *ff1_b, const float *ff2_w, const float *ff2_b) {
  const float scale = 1.0f / sqrtf((float)TRF_DH);
  // attention block: z = z + out_proj(attention(norm1(z)))
  for (int t = 0; t < DS_T; t++) {
    const float *n = trf_n + t * TRF_D;
    trf_layernorm(trf_z + t * TRF_D, n1g, n1b, trf_n + t * TRF_D);
    for (int r = 0; r < TRF_D; r++) {
      float q = qkv_b[r], k = qkv_b[TRF_D + r], v = qkv_b[2 * TRF_D + r];
      const float *wq = qkv_w + (uint32_t)r * TRF_D, *wk = wq + (uint32_t)TRF_D * TRF_D, *wv = wk + (uint32_t)TRF_D * TRF_D;
      for (int j = 0; j < TRF_D; j++) { q += wq[j] * n[j]; k += wk[j] * n[j]; v += wv[j] * n[j]; }
      trf_q[t * TRF_D + r] = q * scale; trf_k[t * TRF_D + r] = k; trf_v[t * TRF_D + r] = v;
    }
  }
  for (int hd = 0; hd < TRF_HEADS; hd++) {
    const int o = hd * TRF_DH;
    for (int i = 0; i < DS_T; i++) {
      float mx = -1e30f, sum = 0.0f;
      for (int j = 0; j < DS_T; j++) {
        float sc = 0.0f;
        for (int d = 0; d < TRF_DH; d++) sc += trf_q[i * TRF_D + o + d] * trf_k[j * TRF_D + o + d];
        trf_p[j] = sc;
        if (sc > mx) mx = sc;
      }
      for (int j = 0; j < DS_T; j++) { trf_p[j] = expf(trf_p[j] - mx); sum += trf_p[j]; }
      for (int d = 0; d < TRF_DH; d++) {
        float acc = 0.0f;
        for (int j = 0; j < DS_T; j++) acc += trf_p[j] * trf_v[j * TRF_D + o + d];
        trf_a[i * TRF_D + o + d] = acc / sum;
      }
    }
  }
  for (int t = 0; t < DS_T; t++)
    for (int r = 0; r < TRF_D; r++) {
      float acc = out_b[r];
      const float *w = out_w + (uint32_t)r * TRF_D, *a = trf_a + t * TRF_D;
      for (int j = 0; j < TRF_D; j++) acc += w[j] * a[j];
      trf_z[t * TRF_D + r] += acc;
    }
  // feed-forward block: z = z + ff2(relu(ff1(norm2(z))))
  for (int t = 0; t < DS_T; t++) {
    float *n = trf_n + t * TRF_D;
    trf_layernorm(trf_z + t * TRF_D, n2g, n2b, n);
    for (int r = 0; r < 4 * TRF_D; r++) {
      float acc = ff1_b[r];
      const float *w = ff1_w + (uint32_t)r * TRF_D;
      for (int j = 0; j < TRF_D; j++) acc += w[j] * n[j];
      trf_ff[r] = acc > 0.0f ? acc : 0.0f;
    }
    for (int r = 0; r < TRF_D; r++) {
      float acc = ff2_b[r];
      const float *w = ff2_w + (uint32_t)r * 4 * TRF_D;
      for (int j = 0; j < 4 * TRF_D; j++) acc += w[j] * trf_ff[j];
      trf_z[t * TRF_D + r] += acc;
    }
  }
}

static float trf_predict(const float *x) {
  for (int t = 0; t < DS_T; t++)
    for (int r = 0; r < TRF_D; r++) {
      float acc = TRF_INP_B[r] + TRF_POS[t * TRF_D + r];
      const float *w = TRF_INP_W + (uint32_t)r * DS_S;
      for (int j = 0; j < DS_S; j++) acc += w[j] * x[t * DS_S + j];
      trf_z[t * TRF_D + r] = acc;
    }
  trf_layer(TRF0_N1_G, TRF0_N1_B, TRF0_QKV_W, TRF0_QKV_B, TRF0_OUT_W, TRF0_OUT_B, TRF0_N2_G, TRF0_N2_B, TRF0_FF1_W, TRF0_FF1_B, TRF0_FF2_W, TRF0_FF2_B);
  trf_layer(TRF1_N1_G, TRF1_N1_B, TRF1_QKV_W, TRF1_QKV_B, TRF1_OUT_W, TRF1_OUT_B, TRF1_N2_G, TRF1_N2_B, TRF1_FF1_W, TRF1_FF1_B, TRF1_FF2_W, TRF1_FF2_B);
  trf_layernorm(trf_z + (DS_T - 1) * TRF_D, TRF_NF_G, TRF_NF_B, trf_last);
  float out = TRF_HEAD_B;
  for (int j = 0; j < TRF_D; j++) out += TRF_HEAD_W[j] * trf_last[j];
  return rul_clip(out * RUL_CAP);
}
#endif
