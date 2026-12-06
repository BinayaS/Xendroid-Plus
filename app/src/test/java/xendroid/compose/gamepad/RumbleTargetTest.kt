package xendroid.compose.gamepad

import android.os.VibrationEffect
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RumbleTargetTest {
    private fun motors(left: Int, right: Int): Long = (left.toLong() shl 16) or right.toLong()

    @Test fun resolveVibratorSourcePrefersControllerMotorAndRestrictsFallbackToPlayerOne() {
        // P1 with its own motor always uses CONTROLLER even when system fallback is enabled.
        assertEquals(
            VibratorSource.CONTROLLER,
            resolveVibratorSource(slot = 0, deviceHasVibrator = true, systemHasVibrator = true, fallbackEnabled = true),
        )
        assertEquals(
            VibratorSource.CONTROLLER,
            resolveVibratorSource(slot = 0, deviceHasVibrator = true, systemHasVibrator = false, fallbackEnabled = false),
        )

        // P1 without a controller motor falls back to the system motor only when both available and enabled.
        assertEquals(
            VibratorSource.SYSTEM_FALLBACK,
            resolveVibratorSource(slot = 0, deviceHasVibrator = false, systemHasVibrator = true, fallbackEnabled = true),
        )
        assertEquals(
            VibratorSource.NONE,
            resolveVibratorSource(slot = 0, deviceHasVibrator = false, systemHasVibrator = true, fallbackEnabled = false),
        )
        assertEquals(
            VibratorSource.NONE,
            resolveVibratorSource(slot = 0, deviceHasVibrator = false, systemHasVibrator = false, fallbackEnabled = true),
        )

        // P2-P4 NEVER fall back to the device's system motor.
        for (slot in listOf(1, 2, 3, -1)) {
            assertEquals(
                VibratorSource.NONE,
                resolveVibratorSource(slot = slot, deviceHasVibrator = false, systemHasVibrator = true, fallbackEnabled = true),
            )
            assertEquals(
                VibratorSource.CONTROLLER,
                resolveVibratorSource(slot = slot, deviceHasVibrator = true, systemHasVibrator = true, fallbackEnabled = true),
            )
        }
    }

    @Test fun uiSystemFallbackHelperMatchesPlayerOneAndUnassignedOnly() {
        assertTrue(usesSystemRumbleFallback(deviceHasVibrator = false, systemFallbackAvailable = true, fallbackEnabled = true, slot = null))
        assertTrue(usesSystemRumbleFallback(deviceHasVibrator = false, systemFallbackAvailable = true, fallbackEnabled = true, slot = 0))
        assertFalse(usesSystemRumbleFallback(deviceHasVibrator = false, systemFallbackAvailable = true, fallbackEnabled = true, slot = 1))
        assertFalse(usesSystemRumbleFallback(deviceHasVibrator = false, systemFallbackAvailable = true, fallbackEnabled = true, slot = 2))
        assertFalse(usesSystemRumbleFallback(deviceHasVibrator = false, systemFallbackAvailable = true, fallbackEnabled = true, slot = 3))
        assertFalse(usesSystemRumbleFallback(deviceHasVibrator = true, systemFallbackAvailable = true, fallbackEnabled = true, slot = 0))
        assertFalse(usesSystemRumbleFallback(deviceHasVibrator = false, systemFallbackAvailable = false, fallbackEnabled = true, slot = 0))
        assertFalse(usesSystemRumbleFallback(deviceHasVibrator = false, systemFallbackAvailable = true, fallbackEnabled = false, slot = 0))
    }

    @Test fun effectiveVibrationAmplitudeHandlesZeroDefaultAmplitudeAndClamping() {
        assertEquals(0, effectiveVibrationAmplitude(0, hasAmplitudeControl = true))
        assertEquals(0, effectiveVibrationAmplitude(-1, hasAmplitudeControl = true))
        assertEquals(0, effectiveVibrationAmplitude(-42, hasAmplitudeControl = false))
        assertEquals(0, effectiveVibrationAmplitude(0, hasAmplitudeControl = false))

        assertEquals(VibrationEffect.DEFAULT_AMPLITUDE, effectiveVibrationAmplitude(1, hasAmplitudeControl = false))
        assertEquals(VibrationEffect.DEFAULT_AMPLITUDE, effectiveVibrationAmplitude(128, hasAmplitudeControl = false))
        assertEquals(VibrationEffect.DEFAULT_AMPLITUDE, effectiveVibrationAmplitude(255, hasAmplitudeControl = false))
        assertEquals(VibrationEffect.DEFAULT_AMPLITUDE, effectiveVibrationAmplitude(500, hasAmplitudeControl = false))

        assertEquals(1, effectiveVibrationAmplitude(1, hasAmplitudeControl = true))
        assertEquals(179, effectiveVibrationAmplitude(179, hasAmplitudeControl = true))
        assertEquals(255, effectiveVibrationAmplitude(255, hasAmplitudeControl = true))
        assertEquals(255, effectiveVibrationAmplitude(300, hasAmplitudeControl = true))
    }

    @Test fun planRumbleShotCoversAllStateTransitions() {
        // 0 -> + with amplitude control
        assertEquals(
            RumbleDispatch(
                source = VibratorSource.SYSTEM_FALLBACK,
                action = RumbleAction.VIBRATE,
                trackedAmplitude = 179,
                effectAmplitude = 179,
            ),
            planRumbleShot(
                source = VibratorSource.SYSTEM_FALLBACK,
                rawMotors = motors(65535, 0),
                intensity = RumbleIntensity.MEDIUM,
                previousAmplitude = 0,
                hasAmplitudeControl = true,
            ),
        )

        // 0 -> + without amplitude control keeps trackedAmplitude > 0 while emitting DEFAULT_AMPLITUDE (-1)
        assertEquals(
            RumbleDispatch(
                source = VibratorSource.SYSTEM_FALLBACK,
                action = RumbleAction.VIBRATE,
                trackedAmplitude = 179,
                effectAmplitude = VibrationEffect.DEFAULT_AMPLITUDE,
            ),
            planRumbleShot(
                source = VibratorSource.SYSTEM_FALLBACK,
                rawMotors = motors(65535, 0),
                intensity = RumbleIntensity.MEDIUM,
                previousAmplitude = 0,
                hasAmplitudeControl = false,
            ),
        )

        // + -> 0 cancels
        assertEquals(
            RumbleDispatch(
                source = VibratorSource.SYSTEM_FALLBACK,
                action = RumbleAction.CANCEL,
                trackedAmplitude = 0,
                effectAmplitude = 0,
            ),
            planRumbleShot(
                source = VibratorSource.SYSTEM_FALLBACK,
                rawMotors = 0L,
                intensity = RumbleIntensity.HIGH,
                previousAmplitude = 179,
                hasAmplitudeControl = true,
            ),
        )

        // 0 -> 0 is a no-op
        assertEquals(
            RumbleDispatch(
                source = VibratorSource.CONTROLLER,
                action = RumbleAction.NONE,
                trackedAmplitude = 0,
                effectAmplitude = 0,
            ),
            planRumbleShot(
                source = VibratorSource.CONTROLLER,
                rawMotors = 0L,
                intensity = RumbleIntensity.HIGH,
                previousAmplitude = 0,
                hasAmplitudeControl = true,
            ),
        )

        // RumbleIntensity.OFF cancels if previously vibrating, otherwise no-op
        assertEquals(
            RumbleDispatch(
                source = VibratorSource.CONTROLLER,
                action = RumbleAction.CANCEL,
                trackedAmplitude = 0,
                effectAmplitude = 0,
            ),
            planRumbleShot(
                source = VibratorSource.CONTROLLER,
                rawMotors = motors(65535, 65535),
                intensity = RumbleIntensity.OFF,
                previousAmplitude = 200,
                hasAmplitudeControl = true,
            ),
        )
        assertEquals(
            RumbleDispatch(
                source = VibratorSource.CONTROLLER,
                action = RumbleAction.NONE,
                trackedAmplitude = 0,
                effectAmplitude = 0,
            ),
            planRumbleShot(
                source = VibratorSource.CONTROLLER,
                rawMotors = motors(65535, 65535),
                intensity = RumbleIntensity.OFF,
                previousAmplitude = 0,
                hasAmplitudeControl = true,
            ),
        )

        // VibratorSource.NONE is no-op when idle and cancels/clears when previously active
        assertEquals(
            RumbleDispatch(
                source = VibratorSource.NONE,
                action = RumbleAction.NONE,
                trackedAmplitude = 0,
                effectAmplitude = 0,
            ),
            planRumbleShot(
                source = VibratorSource.NONE,
                rawMotors = motors(65535, 65535),
                intensity = RumbleIntensity.HIGH,
                previousAmplitude = 0,
                hasAmplitudeControl = true,
            ),
        )
        assertEquals(
            RumbleDispatch(
                source = VibratorSource.NONE,
                action = RumbleAction.CANCEL,
                trackedAmplitude = 0,
                effectAmplitude = 0,
            ),
            planRumbleShot(
                source = VibratorSource.NONE,
                rawMotors = motors(65535, 65535),
                intensity = RumbleIntensity.HIGH,
                previousAmplitude = 120,
                hasAmplitudeControl = true,
            ),
        )
    }
}
