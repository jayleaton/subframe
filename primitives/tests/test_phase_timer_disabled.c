/*
 * test_phase_timer_disabled.c — Verifies LMF_ENABLE_PHASE_TIMER=0 compiles to zero
 * telemetry writes / zero overhead even when LMF_STEP_FLAG_CAPTURE_PHASE is set.
 */
#define LMF_ENABLE_PHASE_TIMER 0
#include "lmf_phase_timer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LMF_ASSERT(cond)                                                     \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

int main(void) {
    LmfPhaseSample samples[2];
    memset(samples, 0x5A, sizeof(samples));
    LmfStepTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    tel.struct_size = (uint32_t)sizeof(LmfStepTelemetry);
    tel.abi_version = LMF_ABI_VERSION;
    tel.phases_cap = 2u;
    tel.phases = samples;

    LmfPhaseTimer timer;
    memset(&timer, 0, sizeof(timer));

    LMF_PHASE_TIMER_INIT(&timer, LMF_STEP_FLAG_CAPTURE_PHASE, &tel);
    LMF_PHASE_BEGIN(&timer, 1u, "decode");
    LMF_PHASE_END(&timer, 7u);
    LMF_PHASE_RECORD_NS(&timer, 2u, "head", 1u, 42000u);

    /* Direct inline entrypoints must also be no-ops. */
    lmf_phase_timer_init(&timer, LMF_STEP_FLAG_CAPTURE_PHASE, &tel);
    lmf_phase_timer_begin(&timer, 3u, "direct");
    lmf_phase_timer_end(&timer, 2u);
    lmf_phase_timer_record_ns(&timer, 4u, "direct_ns", 1u, 100u);

    LMF_ASSERT(tel.phases_written == 0u);
    /* Sentinel bytes in samples must remain untouched. */
    LMF_ASSERT(samples[0].phase_id == 0x5A5A5A5Au);
    LMF_ASSERT(samples[1].phase_id == 0x5A5A5A5Au);

    printf("test_phase_timer_disabled: PASS (1 test group)\n");
    return 0;
}
