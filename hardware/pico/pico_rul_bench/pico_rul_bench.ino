// =====================================================================================================
//  Pico RUL benchmark  (CSCI 504 Data Mining, team T7, edge measurement extension)
//
//  Runs the three Presentation 2 models (XGBoost, LSTM, Transformer) on a Raspberry Pi Pico and measures
//  the real time per prediction. The models are the trained seed-42 models, exported to C by the notebook.
//  The input is replayed test data: the last window of 10 test engines, stored in flash.
//
//  HOW TO USE
//    1. Arduino IDE, board "Raspberry Pi Pico" (Arduino-Pico core), Flash Size "2MB (no FS)".
//    2. Set DATASET below to 1, upload, open the Serial Monitor (115200 baud). The run starts by itself.
//    3. When "#DONE" appears: copy ALL the text into a file  pico_log_FD001.txt  next to the notebook.
//    4. Set DATASET to 4, upload again, save the text as  pico_log_FD004.txt.
//  The LSTM is slow on this board (several seconds per prediction). A full run takes a few minutes.
// =====================================================================================================
#define DATASET 4          // 1 = FD001 (window 40, 14 sensors),  4 = FD004 (window 50, 15 sensors)

#if DATASET == 1
#include "src/fd001_data.h"
#include "src/fd001_xgb.h"
#include "src/fd001_lstm.h"
#include "src/fd001_trf.h"
#elif DATASET == 4
#include "src/fd004_data.h"
#include "src/fd004_xgb.h"
#include "src/fd004_lstm.h"
#include "src/fd004_trf.h"
#else
#error "DATASET must be 1 or 4"
#endif
#include "src/rul_infer.h"

extern "C" {
extern char __flash_binary_start __attribute__((weak));   // start and end of the program image in flash (set by the linker)
extern char __flash_binary_end __attribute__((weak));
}

typedef float (*predict_fn)(const float *);

// Time one model on every replayed engine. `reps` repeats a fast model so the timer resolution does not matter.
static void bench(const char *name, predict_fn predict, const float *ref, unsigned long model_bytes, int reps) {
  float max_diff = 0.0f, sq_err = 0.0f;
  double sum_us = 0.0;
  float min_us = 1e30f, max_us = 0.0f;
  for (int i = 0; i < DS_N; i++) {
    const float *x = DS_X + (uint32_t)i * DS_T * DS_S;
    digitalWrite(LED_BUILTIN, i & 1);
    float p = 0.0f;
    const uint32_t t0 = micros();
    for (int r = 0; r < reps; r++) p = predict(x);
    const float us = (float)(uint32_t)(micros() - t0) / reps;
    const float diff = fabsf(p - ref[i]);
    if (diff > max_diff) max_diff = diff;
    sq_err += (p - DS_Y[i]) * (p - DS_Y[i]);
    sum_us += us;
    if (us < min_us) min_us = us;
    if (us > max_us) max_us = us;
    // P, dataset, model, engine, prediction on the board, prediction in Python, true RUL, microseconds
    Serial.printf("P,%s,%s,%u,%.4f,%.4f,%.1f,%.1f\n", DS_NAME, name, (unsigned)DS_ENGINE[i], p, ref[i], DS_Y[i], us);
  }
  // S, dataset, model, engines, mean us, min us, max us, largest difference to Python, RMSE on these engines, model bytes
  Serial.printf("S,%s,%s,%d,%.1f,%.1f,%.1f,%.5f,%.3f,%lu\n", DS_NAME, name, DS_N, (float)(sum_us / DS_N), min_us, max_us, max_diff,
                sqrtf(sq_err / DS_N), model_bytes);
}

static void run_all() {
  const char *chip = "unknown";
  unsigned long f_cpu = 0, heap = 0;
#if defined(PICO_RP2350) && PICO_RP2350
  chip = "RP2350";
#elif defined(ARDUINO_ARCH_RP2040)
  chip = "RP2040";
#endif
#if defined(ARDUINO_ARCH_RP2040)
  f_cpu = (unsigned long)rp2040.f_cpu();
  heap = (unsigned long)rp2040.getFreeHeap();
#endif
  unsigned long image = 0;
  if (&__flash_binary_start && &__flash_binary_end) image = (unsigned long)(&__flash_binary_end - &__flash_binary_start);
  Serial.println("#START pico_rul_bench");
  // B, chip, CPU clock in Hz, program image in flash (bytes), free heap (bytes), dataset, window, sensors, engines
  Serial.printf("B,%s,%lu,%lu,%lu,%s,%d,%d,%d\n", chip, f_cpu, image, heap, DS_NAME, DS_T, DS_S, DS_N);
  Serial.println("# XGBoost ...");
  bench("XGBoost", xgb_predict, DS_REF_XGBOOST, (unsigned long)XGB_BYTES, 20);
  Serial.println("# Transformer ... (a few seconds per engine)");
  bench("Transformer", trf_predict, DS_REF_TRANSFORMER, (unsigned long)TRF_BYTES, 1);
  Serial.println("# LSTM ... (the slow one, be patient)");
  bench("LSTM", lstm_predict, DS_REF_LSTM, (unsigned long)LSTM_BYTES, 1);
  Serial.println("#DONE  copy all lines from #START to here into the log file. Send any key to run again.");
  digitalWrite(LED_BUILTIN, LOW);
}

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(115200);
  while (!Serial) {                       // wait until the Serial Monitor is opened
    digitalWrite(LED_BUILTIN, (millis() / 250) & 1);
    delay(10);
  }
  delay(500);
  run_all();
}

void loop() {
  if (Serial.available()) {
    while (Serial.available()) Serial.read();
    run_all();
  }
  delay(50);
}
