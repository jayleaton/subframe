/*
 * test_phase_timer_disabled.c — Verifies RK_ENABLE_PHASE_TIMER=0 compiles to zero
 * telemetry writes / zero overhead even when RK_STEP_FLAG_CAPTURE_PHASE is set.
 */
#define RK_ENABLE_PHASE_TIMER 0
#include "rk_phase_timer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RK_ASSERT(cond)                                                     \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

int main(void) {
    RkPhaseSample samples[2];
    memset(samples, 0x5A, sizeof(samples));
    RkStepTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    tel.struct_size = (uint32_t)sizeof(RkStepTelemetry);
    tel.abi_version = RK_ABI_VERSION;
    tel.phases_cap = 2u;
    tel.phases = samples;

    RkPhaseTimer timer;
    memset(&timer, 0, sizeof(timer));

    RK_PHASE_TIMER_INIT(&timer, RK_STEP_FLAG_CAPTURE_PHASE, &tel);
    RK_PHASE_BEGIN(&timer, 1u, "decode");
    RK_PHASE_END(&timer, 7u);
    RK_PHASE_RECORD_NS(&timer, 2u, "head", 1u, 42000u);

    /* Direct inline entrypoints must also be no-ops. */
    rk_phase_timer_init(&timer, RK_STEP_FLAG_CAPTURE_PHASE, &tel);
    rk_phase_timer_begin(&timer, 3u, "direct");
    rk_phase_timer_end(&timer, 2u);
    rk_phase_timer_record_ns(&timer, 4u, "direct_ns", 1u, 100u);

    RK_ASSERT(tel.phases_written == 0u);
    /* Sentinel bytes in samples must remain untouched. */
    RK_ASSERT(samples[0].phase_id == 0x5A5A5A5Au);
    RK_ASSERT(samples[1].phase_id == 0x5A5A5A5Au);

    printf("test_phase_timer_disabled: PASS (1 test group)\n");
    return 0;
}
