/*
 * rk_phase_timer.h — Strictly opt-in compile-time & flag-gated phase waterfall timer.
 *
 * Properties:
 *   - Compile with -DRK_ENABLE_PHASE_TIMER=0 for literally zero instructions and zero
 *     clock/telemetry overhead on hot decode paths.
 *   - When compiled in (default RK_ENABLE_PHASE_TIMER=1), runtime capture is gated
 *     strictly by RK_STEP_FLAG_CAPTURE_PHASE (CLI --profile). Zero env vars.
 *   - Writes directly into caller-owned RkStepTelemetry.phases with zero allocations.
 */
#ifndef RK_PHASE_TIMER_H
#define RK_PHASE_TIMER_H

#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "recipe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef RK_ENABLE_PHASE_TIMER
#define RK_ENABLE_PHASE_TIMER 1
#endif

#if RK_ENABLE_PHASE_TIMER

typedef struct RkPhaseTimer {
    RkStepTelemetry *telemetry;
    uint64_t         active_start_ns;
    uint32_t         enabled;
    uint32_t         active_phase_id;
    char             active_name[24];
} RkPhaseTimer;

static inline uint64_t rk_phase_now_ns(void) {
    struct timespec ts;
#if defined(CLOCK_MONOTONIC)
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    }
#endif
    if (timespec_get(&ts, TIME_UTC) != 0) {
        return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    }
    return 0u;
}

static inline void rk_phase_copy_name(char dst[24], const char *src) {
    memset(dst, 0, 24u);
    if (src == NULL) {
        return;
    }
    size_t len = strlen(src);
    if (len >= 24u) {
        len = 23u;
    }
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static inline void rk_phase_timer_init(
    RkPhaseTimer *timer,
    uint32_t step_flags,
    RkStepTelemetry *telemetry
) {
    if (timer == NULL) {
        return;
    }
    memset(timer, 0, sizeof(*timer));
    if ((step_flags & RK_STEP_FLAG_CAPTURE_PHASE) != 0u
        && telemetry != NULL
        && telemetry->phases != NULL
        && telemetry->phases_cap > 0u) {
        timer->telemetry = telemetry;
        timer->enabled = 1u;
    }
}

static inline void rk_phase_timer_record_ns(
    RkPhaseTimer *timer,
    uint32_t phase_id,
    const char *name,
    uint32_t launches,
    uint64_t duration_ns
) {
    if (timer == NULL || timer->enabled == 0u || timer->telemetry == NULL) {
        return;
    }
    RkStepTelemetry *tel = timer->telemetry;
    if (tel->phases_written >= tel->phases_cap) {
        return;
    }
    RkPhaseSample *slot = &tel->phases[tel->phases_written];
    slot->phase_id = phase_id;
    slot->launches = launches;
    slot->duration_ns = duration_ns;
    rk_phase_copy_name(slot->name, name);
    tel->phases_written += 1u;
}

static inline void rk_phase_timer_begin(
    RkPhaseTimer *timer,
    uint32_t phase_id,
    const char *name
) {
    if (timer == NULL || timer->enabled == 0u) {
        return;
    }
    timer->active_phase_id = phase_id;
    rk_phase_copy_name(timer->active_name, name);
    timer->active_start_ns = rk_phase_now_ns();
}

static inline void rk_phase_timer_end(RkPhaseTimer *timer, uint32_t launches) {
    if (timer == NULL || timer->enabled == 0u) {
        return;
    }
    uint64_t end_ns = rk_phase_now_ns();
    uint64_t dur = (end_ns >= timer->active_start_ns)
        ? (end_ns - timer->active_start_ns)
        : 0u;
    rk_phase_timer_record_ns(timer, timer->active_phase_id, timer->active_name, launches, dur);
}

#define RK_PHASE_TIMER_INIT(timer, step_flags, tel) rk_phase_timer_init((timer), (step_flags), (tel))
#define RK_PHASE_BEGIN(timer, phase_id, name)       rk_phase_timer_begin((timer), (phase_id), (name))
#define RK_PHASE_END(timer, launches)               rk_phase_timer_end((timer), (launches))
#define RK_PHASE_RECORD_NS(timer, phase_id, name, launches, ns) \
    rk_phase_timer_record_ns((timer), (phase_id), (name), (launches), (ns))

#else /* RK_ENABLE_PHASE_TIMER == 0: zero-instruction compile-out */

typedef struct RkPhaseTimer {
    uint32_t _disabled;
} RkPhaseTimer;

static inline void rk_phase_timer_init(
    RkPhaseTimer *timer,
    uint32_t step_flags,
    RkStepTelemetry *telemetry
) {
    (void)timer;
    (void)step_flags;
    (void)telemetry;
}

static inline void rk_phase_timer_record_ns(
    RkPhaseTimer *timer,
    uint32_t phase_id,
    const char *name,
    uint32_t launches,
    uint64_t duration_ns
) {
    (void)timer;
    (void)phase_id;
    (void)name;
    (void)launches;
    (void)duration_ns;
}

static inline void rk_phase_timer_begin(
    RkPhaseTimer *timer,
    uint32_t phase_id,
    const char *name
) {
    (void)timer;
    (void)phase_id;
    (void)name;
}

static inline void rk_phase_timer_end(RkPhaseTimer *timer, uint32_t launches) {
    (void)timer;
    (void)launches;
}

#define RK_PHASE_TIMER_INIT(timer, step_flags, tel) ((void)0)
#define RK_PHASE_BEGIN(timer, phase_id, name)       ((void)0)
#define RK_PHASE_END(timer, launches)               ((void)0)
#define RK_PHASE_RECORD_NS(timer, phase_id, name, launches, ns) ((void)0)

#endif /* RK_ENABLE_PHASE_TIMER */

#ifdef __cplusplus
}
#endif

#endif /* RK_PHASE_TIMER_H */
