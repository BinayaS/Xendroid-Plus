package xendroid.compose.savestate

import java.io.File
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import xendroid.compose.R

class SaveStateRepositoryTest {
    @get:Rule val temp = TemporaryFolder()

    @Test fun normalizeTitleIdAcceptsValidHexAndRejectsTraversalAndInvalidInputs() {
        assertEquals("545407F2", SaveStateRepository.normalizeTitleId("545407f2"))
        assertEquals("545407F2", SaveStateRepository.normalizeTitleId("  545407f2  "))
        assertEquals("4D5309C9", SaveStateRepository.normalizeTitleId("4D5309C9"))

        val rejected = listOf(
            null,
            "",
            "   ",
            "../evil",
            "..\\evil",
            "545407F2/..",
            "545407F2\\..",
            "545407FZ",
            "545407F",
            "545407F20",
            "545407F2\u0000",
            "5454/7F2",
        )
        for (raw in rejected) {
            assertNull("Expected rejection for <$raw>", SaveStateRepository.normalizeTitleId(raw))
        }
    }

    @Test fun resolveSlotFilesEnforcesBoundsAndCanonicalContainment() {
        val repo = SaveStateRepository(temp.root)

        assertNull(repo.resolveSlotFiles("545407F2", -1))
        assertNull(repo.resolveSlotFiles("545407F2", SaveStateRepository.SLOT_COUNT))
        assertNull(repo.resolveSlotFiles("../545407F2", 0))
        assertNull(repo.resolveSlotFiles("", 1))

        val canonicalRoot = File(temp.root, SaveStateRepository.SAVESTATES_DIR_NAME).canonicalFile.toPath()
        for (slot in 0 until SaveStateRepository.SLOT_COUNT) {
            val resolved = requireNotNull(repo.resolveSlotFiles("545407f2", slot)) { "slot $slot should resolve" }
            assertEquals(slot, resolved.slotIndex)
            assertEquals("slot_${slot}.xsav", resolved.xsavFile.name)
            assertEquals("slot_${slot}.webp", resolved.thumbnailFile.name)
            assertEquals("545407F2", resolved.titleDir.name)
            assertTrue(resolved.xsavFile.toPath().toAbsolutePath().normalize().startsWith(canonicalRoot))
            assertTrue(resolved.thumbnailFile.toPath().toAbsolutePath().normalize().startsWith(canonicalRoot))
        }
    }

    @Test fun listSlotsCoversAllSixSlotsMetadataFlagsAndSortOrders() {
        val titleId = "545407F2"
        val metaByName = mapOf(
            "slot_0.xsav" to XsavSlotMetadata(
                formatVersion = 3,
                titleId = "545407f2",
                savedTimestampUnix = 1_700_000_200L,
                totalSizeBytes = 1024L,
                relocatableJitStacks = true,
                buildTag = "w7",
            ),
            // slot_2.xsav has null metadata -> corruptHeader = true
            "slot_4.xsav" to XsavSlotMetadata(
                formatVersion = 3,
                titleId = "4D5309C9", // wrong game -> titleMismatch = true
                savedTimestampUnix = 1_700_000_500L,
                totalSizeBytes = 2048L,
                relocatableJitStacks = false,
                buildTag = "w7",
            ),
        )
        val repo = SaveStateRepository(
            storageRoot = temp.root,
            metadataReader = MetadataReader { file -> metaByName[file.name] },
        )

        val dir = File(File(temp.root, SaveStateRepository.SAVESTATES_DIR_NAME), titleId).apply { mkdirs() }
        val f0 = File(dir, "slot_0.xsav").apply { writeBytes(ByteArray(32) { 1 }); setLastModified(1_700_000_100_000L) }
        val f2 = File(dir, "slot_2.xsav").apply { writeBytes(ByteArray(64) { 2 }); setLastModified(1_700_000_300_000L) }
        val f4 = File(dir, "slot_4.xsav").apply { writeBytes(ByteArray(96) { 3 }); setLastModified(1_700_000_050_000L) }

        val byIndex = repo.listSlots(titleId, SaveStateSortOrder.SLOT_INDEX)
        assertEquals(listOf(0, 1, 2, 3, 4, 5), byIndex.map { it.index })
        assertTrue(byIndex[0].isQuickSlot)
        for (i in 1 until SaveStateRepository.SLOT_COUNT) {
            assertFalse(byIndex[i].isQuickSlot)
        }

        // Slot 0: valid, loadable, metadata timestamp wins over file mtime
        assertTrue(byIndex[0].exists)
        assertEquals(f0.length(), byIndex[0].fileSizeBytes)
        assertNotNull(byIndex[0].metadata)
        assertFalse(byIndex[0].corruptHeader)
        assertFalse(byIndex[0].titleMismatch)
        assertTrue(byIndex[0].loadable)
        assertEquals(1_700_000_200_000L, byIndex[0].effectiveTimestampMs)

        // Slot 1: empty
        assertFalse(byIndex[1].exists)
        assertEquals(0L, byIndex[1].fileSizeBytes)
        assertFalse(byIndex[1].loadable)

        // Slot 2: exists but corrupt header (null metadata) -> fallback to file mtime
        assertTrue(byIndex[2].exists)
        assertEquals(f2.length(), byIndex[2].fileSizeBytes)
        assertNull(byIndex[2].metadata)
        assertTrue(byIndex[2].corruptHeader)
        assertFalse(byIndex[2].titleMismatch)
        assertFalse(byIndex[2].loadable)
        assertEquals(f2.lastModified(), byIndex[2].effectiveTimestampMs)

        // Slot 4: exists with another titleId -> titleMismatch
        assertTrue(byIndex[4].exists)
        assertEquals(f4.length(), byIndex[4].fileSizeBytes)
        assertNotNull(byIndex[4].metadata)
        assertFalse(byIndex[4].corruptHeader)
        assertTrue(byIndex[4].titleMismatch)
        assertFalse(byIndex[4].loadable)
        assertEquals(1_700_000_500_000L, byIndex[4].effectiveTimestampMs)

        // MOST_RECENT: occupied descending by effectiveTimestampMs (4: 500s, 2: 300s, 0: 200s), then empty ascending (1, 3, 5)
        val byRecent = repo.listSlots(titleId, SaveStateSortOrder.MOST_RECENT)
        assertEquals(listOf(4, 2, 0, 1, 3, 5), byRecent.map { it.index })
    }

    @Test fun writeThumbnailAtomicCreatesOverwritesAndRejectsEmptyBytesWithoutDestroyingExisting() {
        val repo = SaveStateRepository(temp.root)
        val titleId = "545407F2"
        val firstPayload = byteArrayOf(0x52, 0x49, 0x46, 0x46, 0x10, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50)
        val secondPayload = byteArrayOf(0x52, 0x49, 0x46, 0x46, 0x20, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x01)

        assertTrue(repo.writeThumbnailAtomic(titleId, 1, firstPayload))
        val files = repo.resolveSlotFiles(titleId, 1)!!
        assertTrue(files.thumbnailFile.isFile)
        assertFalse(files.thumbnailTempFile.exists())
        assertArrayEquals(firstPayload, files.thumbnailFile.readBytes())
        assertTrue(repo.listSlots(titleId)[1].hasThumbnail)

        // Overwrite with new content
        assertTrue(repo.writeThumbnailAtomic(titleId, 1, secondPayload))
        assertFalse(files.thumbnailTempFile.exists())
        assertArrayEquals(secondPayload, files.thumbnailFile.readBytes())

        // Empty payload must be rejected WITHOUT deleting the existing valid thumbnail
        assertFalse(repo.writeThumbnailAtomic(titleId, 1, ByteArray(0)))
        assertTrue(files.thumbnailFile.isFile)
        assertFalse(files.thumbnailTempFile.exists())
        assertArrayEquals(secondPayload, files.thumbnailFile.readBytes())

        // Invalid path / slot rejected
        assertFalse(repo.writeThumbnailAtomic("../bad", 1, firstPayload))
        assertFalse(repo.writeThumbnailAtomic(titleId, 6, firstPayload))
    }

    @Test fun deleteSlotRemovesXsavThumbnailTempFilesAndOrphanThumbnails() {
        val repo = SaveStateRepository(temp.root)
        val titleId = "4D5309C9"

        val slot1 = repo.prepareSaveTarget(titleId, 1)!!
        slot1.xsavFile.writeBytes(byteArrayOf(1, 2, 3))
        slot1.thumbnailFile.writeBytes(byteArrayOf(4, 5, 6))
        slot1.xsavTempFile.writeBytes(byteArrayOf(7))
        slot1.thumbnailTempFile.writeBytes(byteArrayOf(8))

        assertTrue(repo.deleteSlot(titleId, 1))
        assertFalse(slot1.xsavFile.exists())
        assertFalse(slot1.thumbnailFile.exists())
        assertFalse(slot1.xsavTempFile.exists())
        assertFalse(slot1.thumbnailTempFile.exists())

        // Orphan thumbnail (no .xsav file present) must also be cleaned up cleanly
        val slot3 = repo.prepareSaveTarget(titleId, 3)!!
        slot3.thumbnailFile.writeBytes(byteArrayOf(9, 10))
        slot3.thumbnailTempFile.writeBytes(byteArrayOf(11))
        assertTrue(repo.listSlots(titleId)[3].hasThumbnail)
        assertFalse(repo.listSlots(titleId)[3].exists)

        assertTrue(repo.deleteSlot(titleId, 3))
        assertFalse(slot3.thumbnailFile.exists())
        assertFalse(slot3.thumbnailTempFile.exists())
        assertFalse(repo.listSlots(titleId)[3].hasThumbnail)

        // Invalid requests return false
        assertFalse(repo.deleteSlot("../evil", 0))
        assertFalse(repo.deleteSlot(titleId, -1))
    }

    @Test fun statusMappingCoversAllNineCodesAndUnknownFallbackAndFormatsSizes() {
        assertEquals(9, SaveStateOpStatus.entries.size)
        val expected = listOf(
            0 to SaveStateOpStatus.OK,
            1 to SaveStateOpStatus.NOT_READY,
            2 to SaveStateOpStatus.INVALID_PATH,
            3 to SaveStateOpStatus.UNSUPPORTED_RESOLUTION_SCALE,
            4 to SaveStateOpStatus.TITLE_MISMATCH,
            5 to SaveStateOpStatus.CORRUPT_OR_TRUNCATED,
            6 to SaveStateOpStatus.UNRELOCATABLE_COLD_START,
            7 to SaveStateOpStatus.AUDIO_PAUSE_TIMEOUT,
            8 to SaveStateOpStatus.IO_OR_INTERNAL_ERROR,
        )
        for ((code, status) in expected) {
            assertEquals(status, SaveStateOpStatus.fromCode(code))
            assertEquals(code, status.code)
        }
        assertEquals(SaveStateOpStatus.IO_OR_INTERNAL_ERROR, SaveStateOpStatus.fromCode(-1))
        assertEquals(SaveStateOpStatus.IO_OR_INTERNAL_ERROR, SaveStateOpStatus.fromCode(9))
        assertEquals(SaveStateOpStatus.IO_OR_INTERNAL_ERROR, SaveStateOpStatus.fromCode(999))

        assertEquals(R.string.savestate_ok_saved, SaveStateStatusMapper.messageRes(SaveStateOpStatus.OK, SaveStateOpKind.SAVE))
        assertEquals(R.string.savestate_ok_loaded, SaveStateStatusMapper.messageRes(SaveStateOpStatus.OK, SaveStateOpKind.LOAD))
        assertEquals(R.string.savestate_ok_undone, SaveStateStatusMapper.messageRes(SaveStateOpStatus.OK, SaveStateOpKind.UNDO))

        val errorStatuses = SaveStateOpStatus.entries.filter { !it.isOk }
        val mappedErrorRes = errorStatuses.map { SaveStateStatusMapper.errorMessageRes(it) }
        assertEquals("Every error status must have a unique message resource", errorStatuses.size, mappedErrorRes.toSet().size)
        mappedErrorRes.forEach { assertNotEquals(0, it) }

        assertEquals("0 B", SaveStateRepository.formatSlotSize(0L))
        assertEquals("0 B", SaveStateRepository.formatSlotSize(-42L))
        assertEquals("512 B", SaveStateRepository.formatSlotSize(512L))
        assertEquals("512 KiB", SaveStateRepository.formatSlotSize(512L * 1024L))
        assertEquals("42.8 MiB", SaveStateRepository.formatSlotSize((42.8 * 1024 * 1024).toLong()))
        assertEquals("1.50 GiB", SaveStateRepository.formatSlotSize((1.5 * 1024 * 1024 * 1024).toLong()))
    }
}
