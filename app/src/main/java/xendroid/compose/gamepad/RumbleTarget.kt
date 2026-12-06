package xendroid.compose.gamepad

import android.os.VibrationEffect

/** Which vibrator actuator plays guest rumble for a controller slot. */
enum class VibratorSource {
    NONE,
    CONTROLLER,
    SYSTEM_FALLBACK,
}

/** What one 50 ms tick of the guest rumble loop should do to the chosen actuator. */
enum class RumbleAction {
    NONE,
    VIBRATE,
    CANCEL,
}

/**
 * Planned actuator command for a single rumble tick.
 *
 * [trackedAmplitude] stays in `0..255` (always `> 0` while vibrating) so the next tick knows
 * whether a cancel is needed even when [effectAmplitude] is [VibrationEffect.DEFAULT_AMPLITUDE] (`-1`).
 */
data class RumbleDispatch(
    val source: VibratorSource,
    val action: RumbleAction,
    val trackedAmplitude: Int,
    val effectAmplitude: Int,
)

/**
 * Picks which motor plays rumble for [slot]:
 * - Always prefers the controller's own motor when [deviceHasVibrator] is true.
 * - Falls back to the device's system motor ONLY for Player 1 (`slot == 0`) when enabled and
 *   available (e.g. handhelds like Odin 2 Portal whose built-in controls expose no InputDevice
 *   vibrator). Players 2–4 never vibrate the device body.
 */
fun resolveVibratorSource(
    slot: Int,
    deviceHasVibrator: Boolean,
    systemHasVibrator: Boolean,
    fallbackEnabled: Boolean,
): VibratorSource = when {
    deviceHasVibrator -> VibratorSource.CONTROLLER
    slot == 0 && systemHasVibrator && fallbackEnabled -> VibratorSource.SYSTEM_FALLBACK
    else -> VibratorSource.NONE
}

/**
 * Whether UI screens (Controls, Controller Test) should treat a controller as using the device's
 * system vibrator fallback: only when it has no motor of its own, fallback is available and
 * enabled, and it is unassigned (`slot == null`, i.e. next in line for P1) or playing as P1.
 */
fun usesSystemRumbleFallback(
    deviceHasVibrator: Boolean,
    systemFallbackAvailable: Boolean,
    fallbackEnabled: Boolean,
    slot: Int?,
): Boolean = !deviceHasVibrator && systemFallbackAvailable && fallbackEnabled && (slot == null || slot == 0)

/**
 * Converts a positive requested amplitude into a safe [VibrationEffect.createOneShot] value:
 * `0` if non-positive, [VibrationEffect.DEFAULT_AMPLITUDE] (`-1`) on HALs without amplitude
 * control, otherwise clamped to `1..255`.
 */
fun effectiveVibrationAmplitude(amplitude: Int, hasAmplitudeControl: Boolean): Int {
    if (amplitude <= 0) return 0
    if (!hasAmplitudeControl) return VibrationEffect.DEFAULT_AMPLITUDE
    return amplitude.coerceIn(1, 255)
}

/** Plans one tick of guest rumble for [source], given [previousAmplitude] from the previous tick. */
fun planRumbleShot(
    source: VibratorSource,
    rawMotors: Long,
    intensity: RumbleIntensity,
    previousAmplitude: Int,
    hasAmplitudeControl: Boolean,
): RumbleDispatch {
    if (source == VibratorSource.NONE) {
        return RumbleDispatch(
            source = VibratorSource.NONE,
            action = if (previousAmplitude > 0) RumbleAction.CANCEL else RumbleAction.NONE,
            trackedAmplitude = 0,
            effectAmplitude = 0,
        )
    }
    val amplitude = rumbleAmplitude(rawMotors, intensity)
    if (amplitude > 0) {
        return RumbleDispatch(
            source = source,
            action = RumbleAction.VIBRATE,
            trackedAmplitude = amplitude,
            effectAmplitude = effectiveVibrationAmplitude(amplitude, hasAmplitudeControl),
        )
    }
    return RumbleDispatch(
        source = source,
        action = if (previousAmplitude > 0) RumbleAction.CANCEL else RumbleAction.NONE,
        trackedAmplitude = 0,
        effectAmplitude = 0,
    )
}
