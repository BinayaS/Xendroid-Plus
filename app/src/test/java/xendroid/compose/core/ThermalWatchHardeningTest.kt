package xendroid.compose.core

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import xendroid.compose.core.ThermalWatch.Level

class ThermalWatchHardeningTest {

    @Test fun nonFiniteAndNegativeHeadroomNeverTriggerFalseTransitions() {
        val watch = ThermalWatch()
        assertNull(watch.sample(Float.NaN, -1))
        assertNull(watch.sample(Float.POSITIVE_INFINITY, -1))
        assertNull(watch.sample(Float.NEGATIVE_INFINITY, -1))
        assertNull(watch.sample(-1f, -1))
        assertNull(watch.sample(-0.001f, 0))
        assertEquals(Level.OK, watch.level)

        // Enter NEAR_LIMIT cleanly, then feed invalid headroom + unknown status (-1):
        // must hold NEAR_LIMIT instead of flapping to OK or jumping to THROTTLING.
        assertEquals(Level.NEAR_LIMIT, watch.sample(0.86f, 0))
        assertNull(watch.sample(Float.NaN, -1))
        assertNull(watch.sample(Float.POSITIVE_INFINITY, -1))
        assertNull(watch.sample(Float.NEGATIVE_INFINITY, -1))
        assertNull(watch.sample(-1f, -1))
        assertEquals(Level.NEAR_LIMIT, watch.level)

        // Enter THROTTLING via valid reading, then unknown status + invalid headroom holds level.
        assertEquals(Level.THROTTLING, watch.sample(1.05f, -1))
        assertNull(watch.sample(Float.NaN, -1))
        assertNull(watch.sample(null, -1))
        assertNull(watch.sample(-5f, Int.MIN_VALUE))
        assertEquals(Level.THROTTLING, watch.level)
    }

    @Test fun unknownNegativeStatusPreservesHysteresisBand() {
        val watch = ThermalWatch(enterAt = 0.85f, leaveBelow = 0.70f)
        // Rise into NEAR_LIMIT with status < 0.
        assertEquals(Level.NEAR_LIMIT, watch.sample(0.85f, -1))
        // Inside hysteresis band [0.70, 0.85) with negative status: stay NEAR_LIMIT.
        assertNull(watch.sample(0.84f, -1))
        assertNull(watch.sample(0.75f, -1))
        assertNull(watch.sample(0.70f, -1))
        assertEquals(Level.NEAR_LIMIT, watch.level)

        // Drop strictly below 0.70 with negative status: recover to OK.
        assertEquals(Level.OK, watch.sample(0.699f, -1))
        // Re-entering hysteresis band from OK must not re-trigger warning.
        assertNull(watch.sample(0.75f, -1))
        assertNull(watch.sample(0.849f, -1))
        assertEquals(Level.OK, watch.level)
    }

    @Test fun severeToNoneTransitionRespectsHeadroomPresenceAndHysteresis() {
        // Case 1: SEVERE -> NONE with headroom absent drops cleanly to OK.
        val noHeadroom = ThermalWatch()
        assertEquals(Level.THROTTLING, noHeadroom.sample(null, 3))
        assertEquals(Level.OK, noHeadroom.sample(null, 0))

        // Case 2: SEVERE -> NONE while headroom is still in [0.70, 0.85) steps down to NEAR_LIMIT (not OK).
        val warmHeadroom = ThermalWatch()
        assertEquals(Level.THROTTLING, warmHeadroom.sample(0.80f, 3))
        assertEquals(Level.NEAR_LIMIT, warmHeadroom.sample(0.75f, 0))
        assertNull(warmHeadroom.sample(0.70f, 0))
        assertEquals(Level.OK, warmHeadroom.sample(0.69f, 0))

        // Case 3: SEVERE -> NONE while headroom is still >= 1.0 stays THROTTLING.
        val stillHot = ThermalWatch()
        assertEquals(Level.THROTTLING, stillHot.sample(1.02f, 3))
        assertNull(stillHot.sample(1.00f, 0))
        assertEquals(Level.THROTTLING, stillHot.level)
    }

    @Test fun systemHeadroomRejectsOutOfRangeValuesAndNeverAltersAdvisoryLevel() {
        val watch = ThermalWatch()
        assertEquals(Level.NEAR_LIMIT, watch.sample(0.90f, 0))

        // Boundary values [0, 100] are accepted.
        val (cpuMin, gpuMax) = watch.recordSystemHeadroom(0f, 100f)
        assertEquals(0f, cpuMin, 0f)
        assertEquals(100f, gpuMax, 0f)
        assertEquals(0f, watch.lastCpuHeadroom!!, 0f)
        assertEquals(100f, watch.lastGpuHeadroom!!, 0f)
        assertEquals(Level.NEAR_LIMIT, watch.level)

        // Out-of-range (< 0, > 100) and non-finite values normalize to -1f (UNAVAILABLE) and clear cached fields.
        val (negCpu, overGpu) = watch.recordSystemHeadroom(-0.01f, 100.01f)
        assertEquals(-1f, negCpu, 0f)
        assertEquals(-1f, overGpu, 0f)
        assertNull(watch.lastCpuHeadroom)
        assertNull(watch.lastGpuHeadroom)
        assertEquals(Level.NEAR_LIMIT, watch.level)

        val (infCpu, negInfGpu) = watch.recordSystemHeadroom(Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)
        assertEquals(-1f, infCpu, 0f)
        assertEquals(-1f, negInfGpu, 0f)
        assertNull(watch.lastCpuHeadroom)
        assertNull(watch.lastGpuHeadroom)
        assertEquals(Level.NEAR_LIMIT, watch.level)
    }

    @Test fun rateLimitedNanHeadroomPreservesNearLimitWithinWindowAndExpiresCleanly() {
        var nowMs = 1_000L
        val watch = ThermalWatch(
            enterAt = 0.85f,
            leaveBelow = 0.70f,
            headroomCacheMs = 20_000L,
            clockMs = { nowMs },
        )

        // Valid reading enters NEAR_LIMIT while thermal status is still LIGHT (1).
        assertEquals(Level.NEAR_LIMIT, watch.sample(0.90f, 1))

        // Polling every 2s triggers Android rate-limit NaN while status remains LIGHT (1):
        // must hold NEAR_LIMIT throughout the 20s cache window without flapping to OK.
        for (tick in 1..10) {
            nowMs += 2_000L
            assertNull(
                "Rate-limited NaN at +${tick * 2}s must not flap NEAR_LIMIT -> OK",
                watch.sample(Float.NaN, 1),
            )
            assertEquals(Level.NEAR_LIMIT, watch.level)
        }

        // Once the 20s cache window expires without a fresh valid headroom, recover cleanly to OK.
        nowMs += 1L
        assertEquals(Level.OK, watch.sample(Float.NaN, 1))
        assertEquals(Level.OK, watch.level)

        // Fresh cool headroom recovers immediately without waiting for cache expiration.
        nowMs += 1_000L
        assertEquals(Level.NEAR_LIMIT, watch.sample(0.88f, 1))
        nowMs += 2_000L
        assertNull(watch.sample(Float.NaN, 1))
        nowMs += 2_000L
        assertEquals(Level.OK, watch.sample(0.65f, 1))

        // Escalation to THROTTLING via status=SEVERE while headroom is NaN must not falsely
        // downgrade when both sensors later return invalid (NaN, -1).
        nowMs += 2_000L
        assertEquals(Level.NEAR_LIMIT, watch.sample(0.86f, 0))
        nowMs += 2_000L
        assertEquals(Level.THROTTLING, watch.sample(Float.NaN, 3))
        nowMs += 2_000L
        assertNull(watch.sample(Float.NaN, -1))
        assertEquals(Level.THROTTLING, watch.level)
    }
}
