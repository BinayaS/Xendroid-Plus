package xendroid.compose.core

import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ExitInfoFormatterTest {
    @get:Rule val folder = TemporaryFolder()

    /** Minimal protobuf builder for tombstone.proto test fixtures. */
    private class Proto {
        private val out = ByteArrayOutputStream()
        private fun varint(value: Long) {
            var v = value
            while (v and 0x7fL.inv() != 0L) {
                out.write(((v and 0x7f) or 0x80).toInt())
                v = v ushr 7
            }
            out.write(v.toInt())
        }
        private fun tag(field: Int, type: Int) = varint(((field shl 3) or type).toLong())
        fun int(field: Int, value: Long) = apply { tag(field, 0); varint(value) }
        fun bytes(field: Int, value: ByteArray) = apply { tag(field, 2); varint(value.size.toLong()); out.write(value) }
        fun str(field: Int, value: String) = bytes(field, value.toByteArray(Charsets.UTF_8))
        fun msg(field: Int, value: Proto) = bytes(field, value.toBytes())
        fun toBytes(): ByteArray = out.toByteArray()
    }

    private fun buildSampleTombstone(frameCount: Int = 3, faultAddress: Long = 0x7f8a123456L): ByteArray {
        val lib = "/data/app/~~RandHash==/xendroid.compose-Ab3d==/lib/arm64/libe.so"
        val frames = (0 until frameCount).map { i ->
            Proto()
                .int(1, 0x1000L + i * 0x10L)
                .str(4, "_ZN2xe3gpu6vulkan5FrameEv_$i")
                .int(5, (i * 4).toLong())
                .str(6, lib)
                .str(8, "deadbeef00$i")
        }
        val crashingThread = Proto()
            .int(1, 4321)
            .str(2, "GPU Commands")
            .also { t -> frames.forEach { t.msg(4, it) } }

        return Proto()
            .int(1, 3)
            .int(5, 4300)
            .int(6, 4321)
            .str(9, "xendroid.compose:emu")
            .msg(
                10,
                Proto()
                    .int(1, 11)
                    .str(2, "SIGSEGV")
                    .int(3, 1)
                    .str(4, "SEGV_MAPERR")
                    .int(8, 1)
                    .int(9, faultAddress),
            )
            .str(14, "fatal in /data/user/0/xendroid.compose/files/secret.bin")
            .msg(15, Proto().str(1, "null pointer dereference"))
            .msg(16, Proto().int(1, 4321).msg(2, crashingThread))
            .toBytes()
    }

    @Test fun formatsCoreExitReasonsWithIsoUtcAndMiBAndCapsRecordCount() {
        val ts = 1_764_600_000_000L // 2025-12-01T14:40:00Z
        val records = listOf(
            ExitInfoFormatter.ExitRecord(
                reasonCode = ExitInfoFormatter.REASON_CRASH,
                processName = "xendroid.compose",
                pid = 1001,
                timestampMs = ts,
                status = 1,
                pssKiB = 102_400L, // 100.0 MiB
                rssKiB = 204_800L, // 200.0 MiB
                importance = 100,
                description = "java.lang.IllegalStateException",
            ),
            ExitInfoFormatter.ExitRecord(
                reasonCode = ExitInfoFormatter.REASON_CRASH_NATIVE,
                processName = "xendroid.compose:emu",
                pid = 1002,
                timestampMs = ts + 1_000L,
                status = 11,
                pssKiB = 1_536_000L, // 1500.0 MiB
                rssKiB = 2_048_000L, // 2000.0 MiB
                importance = 100,
                description = "SIGSEGV",
            ),
            ExitInfoFormatter.ExitRecord(
                reasonCode = ExitInfoFormatter.REASON_ANR,
                processName = "xendroid.compose:emu",
                pid = 1003,
                timestampMs = ts + 2_000L,
                status = 0,
                pssKiB = 512_512L, // 500.5 MiB
                rssKiB = 768_000L, // 750.0 MiB
                importance = 100,
                description = "Input dispatching timed out",
            ),
            ExitInfoFormatter.ExitRecord(
                reasonCode = ExitInfoFormatter.REASON_LOW_MEMORY,
                processName = "xendroid.compose:emu",
                pid = 1004,
                timestampMs = ts + 3_000L,
                status = 9,
                pssKiB = 2_560_000L,
                rssKiB = 3_072_000L,
                importance = 200,
            ),
            ExitInfoFormatter.ExitRecord(
                reasonCode = ExitInfoFormatter.REASON_SIGNALED,
                processName = "xendroid.compose:emu",
                pid = 1005,
                timestampMs = ts + 4_000L,
                status = 9,
                pssKiB = 64_000L,
                rssKiB = 128_000L,
                importance = 100,
            ),
            ExitInfoFormatter.ExitRecord(
                reasonCode = ExitInfoFormatter.REASON_EXCESSIVE_RESOURCE_USAGE,
                processName = "xendroid.compose:emu",
                pid = 1006,
                timestampMs = ts + 5_000L,
                pssKiB = 10_240L,
                rssKiB = 20_480L,
            ),
            ExitInfoFormatter.ExitRecord(
                reasonCode = ExitInfoFormatter.REASON_USER_REQUESTED,
                processName = "xendroid.compose",
                pid = 1007,
                timestampMs = ts + 6_000L,
            ),
            ExitInfoFormatter.ExitRecord(
                reasonCode = ExitInfoFormatter.REASON_EXIT_SELF,
                processName = "xendroid.compose",
                pid = 1008,
                timestampMs = ts + 7_000L,
            ),
            ExitInfoFormatter.ExitRecord(
                reasonCode = ExitInfoFormatter.REASON_OTHER,
                processName = "xendroid.compose:overflow",
                pid = 1009,
                timestampMs = ts + 8_000L,
            ),
        )

        val formatted = ExitInfoFormatter.formatRecords(records)
        assertTrue(formatted.contains("reason=CRASH(4)"))
        assertTrue(formatted.contains("reason=CRASH_NATIVE(5)"))
        assertTrue(formatted.contains("reason=ANR(6)"))
        assertTrue(formatted.contains("reason=LOW_MEMORY(3)"))
        assertTrue(formatted.contains("reason=SIGNALED(2)"))
        assertTrue(formatted.contains("reason=EXCESSIVE_RESOURCE_USAGE(9)"))
        assertTrue(formatted.contains("reason=USER_REQUESTED(10)"))
        assertTrue(formatted.contains("reason=EXIT_SELF(1)"))
        assertTrue(formatted.contains("2025-12-01T14:40:00Z"))
        assertTrue(formatted.contains("pss=100.0 MiB"))
        assertTrue(formatted.contains("rss=200.0 MiB"))
        assertTrue(formatted.contains("pss=500.5 MiB"))
        // Record 9 (index 8) is beyond the 8-record cap and must be omitted.
        assertFalse(formatted.contains("xendroid.compose:overflow"))
        assertFalse(formatted.contains("pid=1009"))
    }

    @Test fun redactsPiiPathsAndIdentitiesAndTruncatesTracesTo64KiB() {
        val hugeTrace = buildString {
            appendLine("at /data/user/0/xendroid.compose/files/private.bin")
            appendLine("rom=/storage/emulated/0/Xbox360/SecretGame.iso")
            appendLine("email=player@example.org ip=192.168.42.7")
            repeat(2000) { i ->
                appendLine("  #frame $i 0123456789abcdef0123456789abcdef0123456789abcdef")
            }
        }
        val record = ExitInfoFormatter.ExitRecord(
            reasonCode = ExitInfoFormatter.REASON_ANR,
            processName = "xendroid.compose:emu",
            pid = 2222,
            timestampMs = 1_764_600_000_000L,
            description = "Blocked opening /storage/emulated/0/Private/Forza.iso from /data/user/0/xendroid.compose/cache/x",
            anrTraceSummary = ExitInfoFormatter.formatAnrTraceSummary(hugeTrace),
        )

        val formatted = ExitInfoFormatter.formatRecords(listOf(record))
        for (secret in listOf(
            "/data/user/0/xendroid.compose",
            "/storage/emulated/0/Xbox360",
            "SecretGame.iso",
            "Forza.iso",
            "player@example.org",
            "192.168.42.7",
        )) {
            assertFalse("Leaked $secret in:\n${formatted.take(600)}", formatted.contains(secret))
        }
        assertTrue(formatted.contains("[storage-path]"))
        assertTrue(formatted.contains("[email]"))
        assertTrue(formatted.contains("[ip]"))
        assertTrue(formatted.contains("[trace truncated]"))
        assertTrue(
            "ANR trace summary must stay <= 64 KiB",
            record.anrTraceSummary!!.toByteArray(Charsets.UTF_8).size <= ExitInfoFormatter.MAX_TRACE_BYTES,
        )
    }

    @Test fun summarizesNativeTombstoneWithRedactedFaultAddrAbiAndTop24Frames() {
        val bytes = buildSampleTombstone(frameCount = 30, faultAddress = 0x7f8a123456L)
        val summary = ExitInfoFormatter.formatTombstoneSummary(bytes, abi = "arm64-v8a")
        assertNotNull(summary)
        val text = summary!!
        assertTrue(text.contains("abi: arm64-v8a"))
        assertTrue(text.contains("SIGSEGV (SEGV_MAPERR)"))
        assertTrue(text.contains("at [addr]"))
        assertFalse("Raw fault address must be redacted", text.contains("7f8a123456"))
        assertFalse("Private path in abort message must be redacted", text.contains("/data/user/0/"))
        assertTrue(text.contains("[storage-path]"))
        assertTrue(text.contains("#00 pc"))
        assertTrue(text.contains("#23 pc"))
        assertFalse("Must cap at top 24 frames", text.contains("#24 pc"))
        assertTrue(text.contains("(6 more frames)"))

        assertNull(ExitInfoFormatter.formatTombstoneSummary(ByteArray(0), abi = "arm64-v8a"))
    }

    @Test fun sanitizedSessionExportIncludesExitInfoLiveAndTraceSummaryButDropsRawTombstone() {
        val tombstoneBytes = buildSampleTombstone(frameCount = 4)
        val summaryText = ExitInfoFormatter.formatTombstoneSummary(tombstoneBytes, abi = "arm64-v8a")!!
        val history = File(folder.root, "session_20261201-120000.zip")
        ZipOutputStream(history.outputStream()).use { zip ->
            zip.putNextEntry(ZipEntry("exit-info.txt"))
            zip.write("reason=CRASH_NATIVE path=/data/user/0/xendroid.compose/a\n".toByteArray())
            zip.closeEntry()
            zip.putNextEntry(ZipEntry("exit-trace-0.tombstone.pb"))
            zip.write("RAW_BINARY_TOMBSTONE_SECRET".toByteArray())
            zip.closeEntry()
            zip.putNextEntry(ZipEntry("exit-trace-0-summary.txt"))
            zip.write(summaryText.toByteArray(Charsets.UTF_8))
            zip.closeEntry()
        }
        val liveExit = folder.newFile("exit-info-live.txt").apply {
            writeText(
                ExitInfoFormatter.formatRecords(
                    listOf(
                        ExitInfoFormatter.ExitRecord(
                            reasonCode = ExitInfoFormatter.REASON_CRASH_NATIVE,
                            processName = "xendroid.compose:emu",
                            pid = 9999,
                            timestampMs = 1_764_600_000_000L,
                            description = "crash in /storage/emulated/0/ROMs/Game.iso",
                        ),
                    ),
                ),
            )
        }

        val shareZip = SanitizedSessionExport.create(
            destination = File(folder.root, "share-exit.zip"),
            histories = listOf(history),
            current = listOf(liveExit to "exit-info-live.txt"),
        )
        assertNotNull(shareZip)

        val entries = mutableMapOf<String, String>()
        ZipInputStream(shareZip!!.inputStream()).use { zip ->
            while (true) {
                val entry = zip.nextEntry ?: break
                entries[entry.name] = zip.readBytes().toString(Charsets.UTF_8)
            }
        }

        assertEquals(
            setOf(
                "sessions/session_20261201-120000/exit-info.txt",
                "sessions/session_20261201-120000/exit-trace-0-summary.txt",
                "current/exit-info-live.txt",
            ),
            entries.keys,
        )
        val joined = entries.values.joinToString("\n")
        assertFalse(joined.contains("RAW_BINARY_TOMBSTONE_SECRET"))
        assertFalse(joined.contains("/data/user/0/"))
        assertFalse(joined.contains("/storage/emulated/0/"))
        assertTrue(joined.contains("SIGSEGV (SEGV_MAPERR)"))
        assertTrue(joined.contains("reason=CRASH_NATIVE(5)"))
    }

    @Test fun redactsHexAddressesInCauseAndAbortAndDataAppPaths() {
        val tombstone = Proto()
            .int(1, 3)
            .int(5, 5100)
            .int(6, 5101)
            .str(9, "xendroid.compose:emu")
            .msg(
                10,
                Proto()
                    .int(1, 11)
                    .str(2, "SIGSEGV")
                    .int(3, 1)
                    .str(4, "SEGV_MAPERR")
                    .int(8, 1)
                    .int(9, 0x7f8a123456L),
            )
            .str(
                14,
                "Check failed ptr=0xdeadbeefcafebabe reading /data/data/xendroid.compose/files/state.bin",
            )
            .msg(
                15,
                Proto().str(
                    1,
                    "Use-after-free at 0x7f8a11223344 (alloc=0x0000007f8a110000) in /data/app/~~Rand123==/xendroid.compose-XyZ==/lib/arm64/libe.so",
                ),
            )
            .toBytes()

        val summary = ExitInfoFormatter.formatTombstoneSummary(tombstone, abi = "arm64-v8a")!!
        for (secret in listOf(
            "7f8a123456",
            "7f8a11223344",
            "7f8a110000",
            "deadbeefcafebabe",
            "/data/data/xendroid.compose",
            "/data/app/~~Rand123==",
        )) {
            assertFalse("Leaked $secret in:\n$summary", summary.contains(secret))
        }
        assertTrue(summary.contains("at [addr]"))
        assertTrue(summary.contains("ptr=[addr]"))
        assertTrue(summary.contains("[storage-path]"))

        // LogRedactor directly redacts /data/data/ and /data/app/ paths while keeping Xbox 360 PCs.
        val redactedAnr = LogRedactor.redact(
            "Opening /data/data/xendroid.compose/cache/x and /data/app/~~SecretHash==/xendroid.compose-Ab3d==/base.apk PC 0x82583D1C",
        )
        assertFalse(redactedAnr.contains("/data/data/"))
        assertFalse(redactedAnr.contains("/data/app/"))
        assertFalse(redactedAnr.contains("SecretHash"))
        assertTrue(redactedAnr.contains("[storage-path]"))
        assertTrue(redactedAnr.contains("0x82583D1C"))
    }
}
