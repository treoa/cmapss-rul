// PC check: run the same C inference as the Pico on every test engine and print the predictions.
// build: gcc -O2 -DDATASET=1 -I<folder with fd001_data.h for all engines> -Ipico_rul_bench/src host_check.c -lm
#include <stdio.h>
#if DATASET == 1
#include "fd001_data.h"
#include "fd001_xgb.h"
#include "fd001_lstm.h"
#include "fd001_trf.h"
#else
#include "fd004_data.h"
#include "fd004_xgb.h"
#include "fd004_lstm.h"
#include "fd004_trf.h"
#endif
#include "rul_infer.h"
int main(void) {
  for (int i = 0; i < DS_N; i++) {
    const float *x = DS_X + (unsigned)i * DS_T * DS_S;
    printf("%d,%.6f,%.6f,%.6f\n", DS_ENGINE[i], xgb_predict(x), lstm_predict(x), trf_predict(x));
  }
  return 0;
}
