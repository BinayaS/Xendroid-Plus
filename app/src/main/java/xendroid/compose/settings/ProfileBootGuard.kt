package xendroid.compose.settings

import java.io.File
import java.io.FileOutputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.Locale
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import xendroid.compose.core.ExitInfoFormatter

/**
 * Clean-room per-game boot watchdog and automatic settings rollback state machine.
 *
 * Lifecycle:
 *  1. Before native boot (`prepareNativeRealPath` / `bootOnce`), call [evaluateBeforeLaunch].
 *     If the previous launch of the same title with the same per-game override fingerprint never
 *     reached [requiredHealthySamples] real guest frames (and was not already rolled back or
 *     running on defaults), returns [RollbackDecision.RollbackTo] with the last known good
 *     overrides (or an empty map to revert to defaults) and records `rolledBackFingerprint` to
 *     prevent infinite rollback loops.
 *  2. Immediately after applying any rollback decision, call [markBootPending] to atomically
 *     persist `PENDING_BOOT` to [storageFile].
 *  3. Feed per-second runtime telemetry into [onFrameSample]. UI-only repaints (`guestFrameMs == 0`
 *     and `averageFps == 0`) NEVER count toward health even when `hostSubmissions` increments.
 *     Only after [requiredHealthySamples] ticks with real guest frame activity and advancing
 *     `hostSubmissions` does the guard transition `PENDING_BOOT -> IDLE` and update
 *     `lastKnownGoodOverrides`.
 */
class ProfileBootGuard(
    private val storageFile: File,
    private val clock: () -> Long = System::currentTimeMillis,
    private val requiredHealthySamples: Int = DEFAULT_REQUIRED_HEALTHY_SAMPLES,
) {
    @Serializable
    enum class BootPhase { IDLE, PENDING_BOOT }

    @Serializable
    data class PendingBoot(
        val titleId: String,
        val configFingerprint: String,
        val startedAtMs: Long,
        val hadCustomOverrides: Boolean,
        val pid: Int = 0,
    )

    @Serializable
    data class GameGuardRecord(
        val titleId: String,
        val phase: BootPhase = BootPhase.IDLE,
        val pending: PendingBoot? = null,
        val lastKnownGoodOverrides: Map<String, String> = emptyMap(),
        val hasLastKnownGood: Boolean = false,
        val rolledBackFingerprint: String? = null,
        val updatedAtMs: Long = 0L,
    )

    @Serializable
    private data class GuardStoreState(
        val version: Int = STORE_VERSION,
        val games: Map<String, GameGuardRecord> = emptyMap(),
    )

    sealed interface RollbackDecision {
        data object NoRollback : RollbackDecision
        data class RollbackTo(
            val targetOverrides: Map<String, String>,
            val failedFingerprint: String,
            val reason: String,
        ) : RollbackDecision
    }

    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
    }

    private var activeTitleId: String? = null
    private var activeOverrides: Map<String, String> = emptyMap()
    private var activeFingerprint: String? = null
    private var healthyGuestSamples: Int = 0
    private var lastObservedSubmissions: Long = 0L
    private var bootConfirmedHealthy: Boolean = false

    val hasActivePending: Boolean
        @Synchronized get() = activeTitleId != null && !bootConfirmedHealthy

    @Synchronized
    fun recordFor(titleId: String): GameGuardRecord? {
        val tid = normalizeTitleId(titleId) ?: return null
        return loadState().games[tid]
    }

    @Synchronized
    fun isPendingFor(titleId: String): Boolean {
        val rec = recordFor(titleId) ?: return false
        return rec.phase == BootPhase.PENDING_BOOT && rec.pending != null
    }

    /**
     * Evaluates whether the previous launch of [titleId] died before reaching healthy guest frames
     * under the same [currentFingerprint]. Persists any state transition atomically.
     */
    @Synchronized
    fun evaluateBeforeLaunch(
        titleId: String,
        currentOverrides: Map<String, String>,
        currentFingerprint: String = computeFingerprint(currentOverrides),
        recentExitReason: Int? = null,
    ): RollbackDecision {
        val tid = normalizeTitleId(titleId) ?: return RollbackDecision.NoRollback
        val state = loadState()
        val record = state.games[tid] ?: return RollbackDecision.NoRollback
        val pending = record.pending
        if (record.phase != BootPhase.PENDING_BOOT || pending == null) {
            return RollbackDecision.NoRollback
        }

        val now = clock()

        // Explicit user stop/cancel is never a settings-induced boot failure.
        if (recentExitReason == ExitInfoFormatter.REASON_USER_REQUESTED ||
            recentExitReason == ExitInfoFormatter.REASON_USER_STOPPED
        ) {
            saveRecord(
                state,
                record.copy(
                    phase = BootPhase.IDLE,
                    pending = null,
                    updatedAtMs = now,
                ),
            )
            return RollbackDecision.NoRollback
        }

        // User manually edited overrides since the failed boot: honor the new configuration.
        if (currentFingerprint != pending.configFingerprint) {
            saveRecord(
                state,
                record.copy(
                    phase = BootPhase.IDLE,
                    pending = null,
                    updatedAtMs = now,
                ),
            )
            return RollbackDecision.NoRollback
        }

        // Anti-loop guards: never roll back defaults, never roll back the same fingerprint twice,
        // and never emit a no-op rollback whose target equals the currently failing configuration.
        val targetOverrides = if (record.hasLastKnownGood) record.lastKnownGoodOverrides else emptyMap()
        val targetFingerprint = computeFingerprint(targetOverrides)
        if (!pending.hadCustomOverrides ||
            currentOverrides.isEmpty() ||
            record.rolledBackFingerprint == currentFingerprint ||
            targetFingerprint == currentFingerprint
        ) {
            saveRecord(
                state,
                record.copy(
                    phase = BootPhase.IDLE,
                    pending = null,
                    rolledBackFingerprint = currentFingerprint,
                    updatedAtMs = now,
                ),
            )
            return RollbackDecision.NoRollback
        }

        val exitDetail = recentExitReason?.let { ExitInfoFormatter.reasonName(it) }
            ?: "unfinished previous boot"
        val reason = "previous boot failed before healthy guest frames ($exitDetail)"

        saveRecord(
            state,
            record.copy(
                phase = BootPhase.IDLE,
                pending = null,
                rolledBackFingerprint = currentFingerprint,
                updatedAtMs = now,
            ),
        )
        return RollbackDecision.RollbackTo(
            targetOverrides = targetOverrides,
            failedFingerprint = currentFingerprint,
            reason = reason,
        )
    }

    /** Atomically records `PENDING_BOOT` for [titleId] before native boot starts. */
    @Synchronized
    fun markBootPending(
        titleId: String,
        currentOverrides: Map<String, String>,
        currentFingerprint: String = computeFingerprint(currentOverrides),
        pid: Int = 0,
    ) {
        val tid = normalizeTitleId(titleId) ?: return
        val now = clock()
        val state = loadState()
        val existing = state.games[tid] ?: GameGuardRecord(titleId = tid)
        val updated = existing.copy(
            phase = BootPhase.PENDING_BOOT,
            pending = PendingBoot(
                titleId = tid,
                configFingerprint = currentFingerprint,
                startedAtMs = now,
                hadCustomOverrides = currentOverrides.isNotEmpty(),
                pid = pid,
            ),
            updatedAtMs = now,
        )
        saveRecord(state, updated)

        activeTitleId = tid
        activeOverrides = currentOverrides.toMap()
        activeFingerprint = currentFingerprint
        healthyGuestSamples = 0
        lastObservedSubmissions = 0L
        bootConfirmedHealthy = false
    }

    /** Clears an active `PENDING_BOOT` without triggering rollback (e.g. user pressed Cancel). */
    @Synchronized
    fun clearPending(titleId: String) {
        val tid = normalizeTitleId(titleId) ?: return
        val state = loadState()
        val existing = state.games[tid] ?: return
        if (existing.phase == BootPhase.PENDING_BOOT || existing.pending != null) {
            saveRecord(
                state,
                existing.copy(
                    phase = BootPhase.IDLE,
                    pending = null,
                    updatedAtMs = clock(),
                ),
            )
        }
        if (activeTitleId == tid) {
            activeTitleId = null
            activeFingerprint = null
            activeOverrides = emptyMap()
            healthyGuestSamples = 0
            bootConfirmedHealthy = false
        }
    }

    /**
     * Feeds one runtime telemetry sample. Returns `true` strictly on the transition from
     * `PENDING_BOOT` to healthy (`IDLE`) once [requiredHealthySamples] real guest-frame samples
     * with advancing [hostSubmissions] have been observed.
     *
     * UI-only repaints (`guestFrameMs <= 0 && averageFps <= 0`) never advance the health counter.
     */
    @Synchronized
    fun onFrameSample(
        isRunning: Boolean,
        guestFrameMs: Double,
        averageFps: Double,
        hostSubmissions: Long,
    ): Boolean {
        if (bootConfirmedHealthy || activeTitleId == null) return false
        if (!isRunning) return false

        val hasRealGuestFrame =
            (guestFrameMs.isFinite() && guestFrameMs > 0.0) ||
                (averageFps.isFinite() && averageFps > 0.0)
        val submissionsAdvanced = hostSubmissions > lastObservedSubmissions
        if (hostSubmissions > lastObservedSubmissions) {
            lastObservedSubmissions = hostSubmissions
        }

        if (!hasRealGuestFrame) {
            healthyGuestSamples = 0
            return false
        }
        if (!submissionsAdvanced) {
            return false
        }

        healthyGuestSamples++
        if (healthyGuestSamples >= requiredHealthySamples.coerceAtLeast(1)) {
            return markBootHealthy()
        }
        return false
    }

    /** Transitions the active pending boot to `IDLE` and persists [lastKnownGoodOverrides]. */
    @Synchronized
    fun markBootHealthy(): Boolean {
        val tid = activeTitleId ?: return false
        if (bootConfirmedHealthy) return false
        val state = loadState()
        val existing = state.games[tid] ?: GameGuardRecord(titleId = tid)
        val updated = existing.copy(
            phase = BootPhase.IDLE,
            pending = null,
            lastKnownGoodOverrides = activeOverrides.toMap(),
            hasLastKnownGood = true,
            rolledBackFingerprint = null,
            updatedAtMs = clock(),
        )
        saveRecord(state, updated)
        bootConfirmedHealthy = true
        return true
    }

    private fun loadState(): GuardStoreState {
        if (!storageFile.isFile || storageFile.length() <= 0L || storageFile.length() > MAX_STORE_BYTES) {
            return GuardStoreState()
        }
        return runCatching {
            json.decodeFromString(GuardStoreState.serializer(), storageFile.readText(Charsets.UTF_8))
        }.getOrDefault(GuardStoreState())
    }

    private fun saveRecord(current: GuardStoreState, record: GameGuardRecord) {
        val nextGames = LinkedHashMap(current.games)
        nextGames[record.titleId] = record
        val encoded = json.encodeToString(
            GuardStoreState.serializer(),
            GuardStoreState(version = STORE_VERSION, games = nextGames),
        )
        writeAtomicUtf8(storageFile, encoded)
    }

    private fun writeAtomicUtf8(target: File, text: String) {
        val parent = requireNotNull(target.parentFile) { "ProfileBootGuard storage file requires a parent directory" }
        check(parent.isDirectory || parent.mkdirs()) { "Cannot create directory for ${target.name}" }
        val tmp = File.createTempFile(".${target.name}.", ".tmp", parent)
        try {
            FileOutputStream(tmp).use { out ->
                out.write(text.toByteArray(Charsets.UTF_8))
                out.fd.sync()
            }
            try {
                Files.move(
                    tmp.toPath(),
                    target.toPath(),
                    StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING,
                )
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(tmp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
        } finally {
            tmp.delete()
        }
    }

    companion object {
        const val FILE_NAME = "profile-boot-guard.json"
        const val DEFAULT_REQUIRED_HEALTHY_SAMPLES = 10
        private const val STORE_VERSION = 1
        private const val MAX_STORE_BYTES = 512 * 1024L
        private val TITLE_ID_REGEX = Regex("[0-9A-F]{8}")

        fun normalizeTitleId(raw: String?): String? {
            val upper = raw?.trim()?.uppercase(Locale.ROOT) ?: return null
            if (!TITLE_ID_REGEX.matches(upper) || upper == "00000000") return null
            return upper
        }

        /**
         * Matches the `:emu` exit record belonging to [pending], preventing cross-game
         * contamination when another title ran and exited cleanly/was force-stopped later.
         *
         * When [pending.pid] is positive, only an exit with the exact same PID matches
         * (preferring `timestampMs >= startedAtMs`). For legacy records without a PID
         * (`pid <= 0`), falls back to the newest `:emu` exit with `timestampMs >= startedAtMs`.
         */
        fun selectMatchingEmuExitReason(
            exits: List<ExitInfoFormatter.ExitRecord>,
            pending: PendingBoot?,
        ): Int? {
            if (pending == null) return null
            val emuExits = exits.filter { it.processName.endsWith(":emu") }
            if (emuExits.isEmpty()) return null
            if (pending.pid > 0) {
                emuExits.firstOrNull { it.pid == pending.pid && it.timestampMs >= pending.startedAtMs }
                    ?.let { return it.reasonCode }
                return emuExits.firstOrNull { it.pid == pending.pid }?.reasonCode
            }
            return emuExits.firstOrNull { it.timestampMs >= pending.startedAtMs }?.reasonCode
        }

        /** Canonical SHA-256 fingerprint of a per-game override map (independent of iteration order). */
        fun computeFingerprint(overrides: Map<String, String>): String {
            val digest = MessageDigest.getInstance("SHA-256")
            overrides.entries.sortedBy { it.key }.forEach { (k, v) ->
                digest.update(k.toByteArray(Charsets.UTF_8))
                digest.update(0.toByte())
                digest.update(v.toByteArray(Charsets.UTF_8))
                digest.update('\n'.code.toByte())
            }
            return digest.digest().joinToString("") { "%02x".format(Locale.ROOT, it) }
        }
    }
}
