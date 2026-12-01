package xendroid.compose.settings

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import xendroid.compose.core.ExitInfoFormatter

class ProfileBootGuardTest {
    @get:Rule val folder = TemporaryFolder()

    private fun storeFile(): File = File(folder.root, ProfileBootGuard.FILE_NAME)

    @Test fun uiOnlyRepaintsNeverClearPendingBootState() {
        val file = storeFile()
        var now = 1_000L
        val guard = ProfileBootGuard(file, clock = { now })
        val overrides = mapOf("GPU|render_target_path" to "rtv", "Vulkan|turnip_debug" to "noconform")

        guard.markBootPending("4D5309C9", overrides)
        assertTrue(file.isFile)
        assertEquals(ProfileBootGuard.BootPhase.PENDING_BOOT, guard.recordFor("4D5309C9")?.phase)

        // 15 UI-only repaints: hostSubmissions advances, but guestFrameMs == 0 and averageFps == 0.
        for (i in 1..15) {
            now += 1_000L
            assertFalse(
                "UI-only repaint #$i must never mark boot healthy",
                guard.onFrameSample(
                    isRunning = true,
                    guestFrameMs = 0.0,
                    averageFps = 0.0,
                    hostSubmissions = i.toLong(),
                ),
            )
        }

        // Reload from disk (simulating process death) -> must still be PENDING_BOOT!
        val reloaded = ProfileBootGuard(file, clock = { now })
        assertEquals(ProfileBootGuard.BootPhase.PENDING_BOOT, reloaded.recordFor("4D5309C9")?.phase)
        assertTrue(reloaded.isPendingFor("4D5309C9"))
    }

    @Test fun tenHealthyGuestSamplesConfirmBootAndPersistLastKnownGood() {
        val file = storeFile()
        var now = 10_000L
        val guard = ProfileBootGuard(file, clock = { now })
        val goodOverrides = mapOf("GPU|framerate_limit" to "30", "CPU|a64_fast_vmx_estimates" to "true")

        guard.markBootPending("545407F2", goodOverrides)

        // Paused samples and stalled submissions must not count.
        assertFalse(guard.onFrameSample(isRunning = false, guestFrameMs = 16.6, averageFps = 60.0, hostSubmissions = 1))
        assertFalse(guard.onFrameSample(isRunning = true, guestFrameMs = 16.6, averageFps = 60.0, hostSubmissions = 0))

        // 9 advancing guest samples -> still pending.
        for (i in 1..9) {
            now += 1_000L
            assertFalse(
                guard.onFrameSample(
                    isRunning = true,
                    guestFrameMs = 33.3,
                    averageFps = 30.0,
                    hostSubmissions = i.toLong(),
                ),
            )
            // Repeat same submission count -> stalled tick must not increment count.
            assertFalse(
                guard.onFrameSample(
                    isRunning = true,
                    guestFrameMs = 33.3,
                    averageFps = 30.0,
                    hostSubmissions = i.toLong(),
                ),
            )
        }
        assertEquals(ProfileBootGuard.BootPhase.PENDING_BOOT, guard.recordFor("545407F2")?.phase)

        // 10th advancing guest sample transitions PENDING_BOOT -> IDLE and saves lastKnownGoodOverrides.
        now += 1_000L
        assertTrue(
            guard.onFrameSample(
                isRunning = true,
                guestFrameMs = 33.3,
                averageFps = 30.0,
                hostSubmissions = 10L,
            ),
        )
        // Subsequent samples are no-ops.
        assertFalse(
            guard.onFrameSample(
                isRunning = true,
                guestFrameMs = 33.3,
                averageFps = 30.0,
                hostSubmissions = 11L,
            ),
        )

        val reloaded = ProfileBootGuard(file, clock = { now })
        val rec = reloaded.recordFor("545407F2")!!
        assertEquals(ProfileBootGuard.BootPhase.IDLE, rec.phase)
        assertTrue(rec.hasLastKnownGood)
        assertEquals(goodOverrides, rec.lastKnownGoodOverrides)
    }

    @Test fun crashBeforeTenFramesTriggersSingleRollbackToLastKnownGood() {
        val file = storeFile()
        var now = 20_000L
        val goodOverrides = mapOf("GPU|framerate_limit" to "30")
        val brokenOverrides = mapOf("GPU|framerate_limit" to "30", "GPU|render_target_path" to "broken_mode")

        // Launch 1: boots cleanly with goodOverrides -> becomes lastKnownGood.
        val launch1 = ProfileBootGuard(file, clock = { now })
        launch1.markBootPending("5454082B", goodOverrides)
        for (i in 1..10) {
            launch1.onFrameSample(isRunning = true, guestFrameMs = 33.0, averageFps = 30.0, hostSubmissions = i.toLong())
        }

        // Launch 2: user applies brokenOverrides, only reaches 3 frames, then process crashes natively.
        now += 5_000L
        val launch2 = ProfileBootGuard(file, clock = { now })
        assertEquals(
            ProfileBootGuard.RollbackDecision.NoRollback,
            launch2.evaluateBeforeLaunch("5454082B", brokenOverrides),
        )
        launch2.markBootPending("5454082B", brokenOverrides)
        for (i in 1..3) {
            launch2.onFrameSample(isRunning = true, guestFrameMs = 33.0, averageFps = 30.0, hostSubmissions = i.toLong())
        }

        // Launch 3: same brokenOverrides -> must trigger RollbackTo(goodOverrides) and record rolledBackFingerprint.
        now += 5_000L
        val launch3 = ProfileBootGuard(file, clock = { now })
        val decision = launch3.evaluateBeforeLaunch(
            titleId = "5454082B",
            currentOverrides = brokenOverrides,
            recentExitReason = ExitInfoFormatter.REASON_CRASH_NATIVE,
        )
        assertTrue(decision is ProfileBootGuard.RollbackDecision.RollbackTo)
        val rollback = decision as ProfileBootGuard.RollbackDecision.RollbackTo
        assertEquals(goodOverrides, rollback.targetOverrides)
        assertEquals(ProfileBootGuard.computeFingerprint(brokenOverrides), rollback.failedFingerprint)
        assertTrue(rollback.reason.contains("CRASH_NATIVE"))

        val persisted = launch3.recordFor("5454082B")!!
        assertEquals(ProfileBootGuard.BootPhase.IDLE, persisted.phase)
        assertEquals(ProfileBootGuard.computeFingerprint(brokenOverrides), persisted.rolledBackFingerprint)
    }

    @Test fun repeatedCrashAfterRollbackOrOnDefaultsNeverEntersRollbackLoop() {
        val file = storeFile()
        var now = 30_000L
        val brokenOverrides = mapOf("Vulkan|vulkan_shader_object" to "true")

        // Launch 1 (no prior LKG): brokenOverrides crashes before 10 frames.
        val launch1 = ProfileBootGuard(file, clock = { now })
        launch1.markBootPending("4D5309C9", brokenOverrides)

        // Launch 2: reverts to empty defaults.
        now += 1_000L
        val launch2 = ProfileBootGuard(file, clock = { now })
        val d2 = launch2.evaluateBeforeLaunch("4D5309C9", brokenOverrides)
        assertTrue(d2 is ProfileBootGuard.RollbackDecision.RollbackTo)
        assertEquals(emptyMap<String, String>(), (d2 as ProfileBootGuard.RollbackDecision.RollbackTo).targetOverrides)

        // Caller applies empty defaults and marks boot pending, then Launch 2 ALSO crashes!
        launch2.markBootPending("4D5309C9", emptyMap())

        // Launch 3 (on defaults after crash): MUST NOT loop rollback!
        now += 1_000L
        val launch3 = ProfileBootGuard(file, clock = { now })
        assertEquals(
            ProfileBootGuard.RollbackDecision.NoRollback,
            launch3.evaluateBeforeLaunch("4D5309C9", emptyMap(), recentExitReason = ExitInfoFormatter.REASON_CRASH_NATIVE),
        )

        // Also test non-empty LKG crashing after rollback: must not loop!
        val good = mapOf("GPU|framerate_limit" to "30")
        val launchA = ProfileBootGuard(file, clock = { now })
        launchA.markBootPending("11223344", good)
        for (i in 1..10) {
            launchA.onFrameSample(isRunning = true, guestFrameMs = 33.0, averageFps = 30.0, hostSubmissions = i.toLong())
        }
        val bad = mapOf("GPU|framerate_limit" to "30", "GPU|readback_resolve" to "full")
        val launchB = ProfileBootGuard(file, clock = { now })
        launchB.markBootPending("11223344", bad) // crashes

        val launchC = ProfileBootGuard(file, clock = { now })
        val dC = launchC.evaluateBeforeLaunch("11223344", bad)
        assertTrue(dC is ProfileBootGuard.RollbackDecision.RollbackTo)
        assertEquals(good, (dC as ProfileBootGuard.RollbackDecision.RollbackTo).targetOverrides)
        // Launch C boots with `good` and ALSO crashes before 10 frames.
        launchC.markBootPending("11223344", good)

        // Launch D: target == current (`good`), so must return NoRollback instead of looping!
        val launchD = ProfileBootGuard(file, clock = { now })
        assertEquals(
            ProfileBootGuard.RollbackDecision.NoRollback,
            launchD.evaluateBeforeLaunch("11223344", good),
        )
    }

    @Test fun manualConfigChangeClearsStalePendingWithoutRevertingNewChoice() {
        val file = storeFile()
        val guard = ProfileBootGuard(file)
        val firstOverrides = mapOf("GPU|draw_resolution_scale_x" to "2")
        val userFixedOverrides = mapOf("GPU|draw_resolution_scale_x" to "1")

        // Previous launch crashed with firstOverrides.
        guard.markBootPending("545407F2", firstOverrides)

        // User manually changed the setting before relaunching -> must NOT revert user's new choice.
        val next = ProfileBootGuard(file)
        assertEquals(
            ProfileBootGuard.RollbackDecision.NoRollback,
            next.evaluateBeforeLaunch("545407F2", userFixedOverrides),
        )
        assertEquals(ProfileBootGuard.BootPhase.IDLE, next.recordFor("545407F2")?.phase)
    }

    @Test fun fingerprintIsOrderIndependentAndUserCancelClearsPending() {
        val fpA = ProfileBootGuard.computeFingerprint(linkedMapOf("a" to "1", "b" to "2"))
        val fpB = ProfileBootGuard.computeFingerprint(linkedMapOf("b" to "2", "a" to "1"))
        val fpC = ProfileBootGuard.computeFingerprint(linkedMapOf("a" to "1", "b" to "3"))
        assertEquals(fpA, fpB)
        assertNotEquals(fpA, fpC)

        val file = storeFile()
        val guard = ProfileBootGuard(file)
        val custom = mapOf("GPU|framerate_limit" to "60")
        guard.markBootPending("4D5309C9", custom)
        guard.clearPending("4D5309C9")
        assertEquals(
            ProfileBootGuard.RollbackDecision.NoRollback,
            ProfileBootGuard(file).evaluateBeforeLaunch("4D5309C9", custom),
        )
    }
}
