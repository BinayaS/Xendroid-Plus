package xendroid.compose.core

import java.time.Instant
import java.time.format.DateTimeFormatter
import java.util.Locale
import xendroid.compose.sessions.Tombstones

/**
 * Clean-room, pure-JVM formatter for Android API 30+ ApplicationExitInfo records and
 * debuggerd protobuf tombstones. Produces bounded, PII-redacted text suitable for
 * inclusion in shared diagnostics ZIPs (`exit-info.txt`, `exit-info-live.txt`,
 * `exit-trace-<n>-summary.txt`).
 */
object ExitInfoFormatter {
    const val REASON_UNKNOWN = 0
    const val REASON_EXIT_SELF = 1
    const val REASON_SIGNALED = 2
    const val REASON_LOW_MEMORY = 3
    const val REASON_CRASH = 4
    const val REASON_CRASH_NATIVE = 5
    const val REASON_ANR = 6
    const val REASON_INITIALIZATION_FAILURE = 7
    const val REASON_PERMISSION_CHANGE = 8
    const val REASON_EXCESSIVE_RESOURCE_USAGE = 9
    const val REASON_USER_REQUESTED = 10
    const val REASON_USER_STOPPED = 11
    const val REASON_DEPENDENCY_DIED = 12
    const val REASON_OTHER = 13
    const val REASON_FREEZER = 14
    const val REASON_PACKAGE_STATE_CHANGE = 15
    const val REASON_PACKAGE_UPDATED = 16

    const val DEFAULT_MAX_RECORDS = 8
    const val MAX_TRACE_BYTES = 64 * 1024
    const val MAX_TOMBSTONE_FRAMES = 24
    private const val MAX_DESCRIPTION_CHARS = 512

    private val FAULT_ADDR_REGEX = Regex("(?i)\\bat\\s+0x[0-9a-f]+")
    private val HEX_ADDR_REGEX = Regex("(?i)\\b0x[0-9a-f]{8,}\\b")

    /**
     * Decoupled representation of an Android `ApplicationExitInfo` entry so formatting,
     * bounding, and redaction remain 100% testable in JUnit4 without Robolectric.
     */
    data class ExitRecord(
        val reasonCode: Int,
        val processName: String,
        val pid: Int,
        val timestampMs: Long,
        val status: Int = 0,
        val pssKiB: Long = 0L,
        val rssKiB: Long = 0L,
        val importance: Int = 0,
        val description: String? = null,
        val nativeTraceSummary: String? = null,
        val anrTraceSummary: String? = null,
    )

    fun reasonName(reasonCode: Int): String = when (reasonCode) {
        REASON_EXIT_SELF -> "EXIT_SELF"
        REASON_SIGNALED -> "SIGNALED"
        REASON_LOW_MEMORY -> "LOW_MEMORY"
        REASON_CRASH -> "CRASH"
        REASON_CRASH_NATIVE -> "CRASH_NATIVE"
        REASON_ANR -> "ANR"
        REASON_INITIALIZATION_FAILURE -> "INITIALIZATION_FAILURE"
        REASON_PERMISSION_CHANGE -> "PERMISSION_CHANGE"
        REASON_EXCESSIVE_RESOURCE_USAGE -> "EXCESSIVE_RESOURCE_USAGE"
        REASON_USER_REQUESTED -> "USER_REQUESTED"
        REASON_USER_STOPPED -> "USER_STOPPED"
        REASON_DEPENDENCY_DIED -> "DEPENDENCY_DIED"
        REASON_FREEZER -> "FREEZER"
        REASON_PACKAGE_STATE_CHANGE -> "PACKAGE_STATE_CHANGE"
        REASON_PACKAGE_UPDATED -> "PACKAGE_UPDATED"
        else -> "OTHER"
    }

    fun formatTimestampUtc(timestampMs: Long): String =
        DateTimeFormatter.ISO_INSTANT.format(Instant.ofEpochMilli(timestampMs.coerceAtLeast(0L)))

    fun formatMiB(kib: Long): String =
        String.format(Locale.ROOT, "%.1f MiB", kib.coerceAtLeast(0L) / 1024.0)

    fun redactFaultAddress(signal: String): String =
        FAULT_ADDR_REGEX.replace(signal, "at [addr]")

    fun redactHexAddresses(text: String): String =
        HEX_ADDR_REGEX.replace(redactFaultAddress(text), "[addr]")

    fun redactMultiline(text: String): String =
        text.lineSequence().joinToString("\n") { LogRedactor.redact(it) }

    fun truncateUtf8(text: String, maxBytes: Int = MAX_TRACE_BYTES): String {
        if (maxBytes <= 0) return ""
        val raw = text.toByteArray(Charsets.UTF_8)
        if (raw.size <= maxBytes) return text
        val marker = "\n[trace truncated]\n"
        val markerBytes = marker.toByteArray(Charsets.UTF_8)
        if (maxBytes <= markerBytes.size) {
            return String(markerBytes, 0, maxBytes, Charsets.UTF_8)
        }
        var limit = maxBytes - markerBytes.size
        while (limit > 0 && (raw[limit].toInt() and 0xC0) == 0x80) {
            limit--
        }
        val prefix = String(raw, 0, limit, Charsets.UTF_8)
        val lastNewline = prefix.lastIndexOf('\n')
        val cleanPrefix = if (lastNewline > 0) prefix.substring(0, lastNewline) else prefix
        return cleanPrefix + marker
    }

    /**
     * Converts a debuggerd protobuf tombstone (`exit-trace-N.tombstone.pb`) into a compact,
     * redacted textual summary (ABI, crashing thread, signal with redacted fault address,
     * cause/abort message, and top [maxFrames] stack frames).
     */
    fun formatTombstoneSummary(
        tombstoneBytes: ByteArray,
        abi: String? = null,
        maxFrames: Int = MAX_TOMBSTONE_FRAMES,
        maxBytes: Int = MAX_TRACE_BYTES,
    ): String? {
        if (tombstoneBytes.isEmpty()) return null
        val boundedFrames = maxFrames.coerceIn(1, 32)
        val crash = Tombstones.parse(tombstoneBytes, maxFrames = boundedFrames) ?: return null
        val rawSummary = buildString {
            abi?.trim()?.takeIf { it.isNotEmpty() }?.let { appendLine("abi: $it") }
            crash.thread?.let { appendLine("thread: $it") }
            crash.signal?.let { appendLine("signal: ${redactHexAddresses(it)}") }
            crash.cause?.let { appendLine("cause: ${redactHexAddresses(it)}") }
            crash.abortMessage?.let { appendLine("abort: ${redactHexAddresses(it)}") }
            if (crash.frames.isNotEmpty()) {
                appendLine("backtrace:")
                crash.frames.forEach { frame ->
                    append("  ")
                    appendLine(frame)
                }
            }
        }.trimEnd()
        if (rawSummary.isEmpty()) return null
        return truncateUtf8(redactMultiline(rawSummary), maxBytes)
    }

    fun formatAnrTraceSummary(rawTrace: String, maxBytes: Int = MAX_TRACE_BYTES): String? {
        val trimmed = rawTrace.trimEnd()
        if (trimmed.isBlank()) return null
        return truncateUtf8(redactMultiline(trimmed), maxBytes)
    }

    /** Formats at most [maxRecords] exit records with ISO-8601 UTC timestamps, MiB memory, and PII redaction. */
    fun formatRecords(
        records: List<ExitRecord>,
        maxRecords: Int = DEFAULT_MAX_RECORDS,
        maxTraceBytes: Int = MAX_TRACE_BYTES,
    ): String {
        val capped = records.take(maxRecords.coerceAtLeast(1))
        if (capped.isEmpty()) return ""
        return buildString {
            capped.forEachIndexed { index, r ->
                val reason = reasonName(r.reasonCode)
                val proc = LogRedactor.redact(r.processName.ifBlank { "<unknown>" })
                appendLine(
                    "[#$index] ${formatTimestampUtc(r.timestampMs)} " +
                        "reason=$reason(${r.reasonCode}) " +
                        "process=$proc " +
                        "pid=${r.pid} " +
                        "status=${r.status} " +
                        "importance=${r.importance} " +
                        "pss=${formatMiB(r.pssKiB)} " +
                        "rss=${formatMiB(r.rssKiB)}",
                )
                r.description?.replace('\r', ' ')?.replace('\n', ' ')?.trim()
                    ?.takeIf { it.isNotEmpty() }
                    ?.take(MAX_DESCRIPTION_CHARS)
                    ?.let { desc ->
                        appendLine("  description: ${LogRedactor.redact(desc)}")
                    }
                r.nativeTraceSummary?.takeIf { it.isNotBlank() }?.let { trace ->
                    val safe = truncateUtf8(redactMultiline(trace.trimEnd()), maxTraceBytes)
                    appendLine("  native_trace:")
                    safe.lineSequence().forEach { line ->
                        append("    ")
                        appendLine(line)
                    }
                }
                r.anrTraceSummary?.takeIf { it.isNotBlank() }?.let { trace ->
                    val safe = truncateUtf8(redactMultiline(trace.trimEnd()), maxTraceBytes)
                    appendLine("  anr_trace:")
                    safe.lineSequence().forEach { line ->
                        append("    ")
                        appendLine(line)
                    }
                }
            }
        }
    }
}
