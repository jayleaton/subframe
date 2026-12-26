/*
 * test_phase_timer_disabled.c — Verifies SF_ENABLE_PHASE_TIMER=0 compiles to zero
 * telemetry writes / zero overhead even when SF_STEP_FLAG_CAPTURE_PHASE is set.
 */
#define SF_ENABLE_PHASE_TIMER 0
#include "sf_phase_timer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SF_ASSERT(cond)                                                     \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

int main(void) {
    SfPhaseSample samples[2];
    memset(samples, 0x5A, sizeof(samples));
    SfStepTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    tel.struct_size = (uint32_t)sizeof(SfStepTelemetry);
    tel.abi_version = SF_ABI_VERSION;
    tel.phases_cap = 2u;
    tel.phases = samples;

    SfPhaseTimer timer;
    memset(&timer, 0, sizeof(timer));

    SF_PHASE_TIMER_INIT(&timer, SF_STEP_FLAG_CAPTURE_PHASE, &tel);
    SF_PHASE_BEGIN(&timer, 1u, "decode");
    SF_PHASE_END(&timer, 7u);
    SF_PHASE_RECORD_NS(&timer, 2u, "head", 1u, 42000u);

    /* Direct inline entrypoints must also be no-ops. */
    sf_phase_timer_init(&timer, SF_STEP_FLAG_CAPTURE_PHASE, &tel);
    sf_phase_timer_begin(&timer, 3u, "direct");
    sf_phase_timer_end(&timer, 2u);
    sf_phase_timer_record_ns(&timer, 4u, "direct_ns", 1u, 100u);

    SF_ASSERT(tel.phases_written == 0u);
    /* Sentinel bytes in samples must remain untouched. */
    SF_ASSERT(samples[0].phase_id == 0x5A5A5A5Au);
    SF_ASSERT(samples[1].phase_id == 0x5A5A5A5Au);

    printf("test_phase_timer_disabled: PASS (1 test group)\n");
    return 0;
}
