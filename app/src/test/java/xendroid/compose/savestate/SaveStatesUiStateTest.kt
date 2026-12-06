package xendroid.compose.savestate

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SaveStatesUiStateTest {
    private fun fakeSlot(
        index: Int,
        exists: Boolean = false,
        hasThumbnail: Boolean = false,
        corruptHeader: Boolean = false,
        titleMismatch: Boolean = false,
    ): SaveStateSlot = SaveStateSlot(
        index = index,
        isQuickSlot = index == SaveStateRepository.QUICK_SLOT_INDEX,
        xsavFile = File("/tmp/savestates/545407F2/slot_${index}.xsav"),
        thumbnailFile = File("/tmp/savestates/545407F2/slot_${index}.webp"),
        exists = exists,
        fileSizeBytes = if (exists) 4096L else 0L,
        fileLastModifiedMs = if (exists) 1_700_000_000_000L else 0L,
        hasThumbnail = hasThumbnail,
        thumbnailLastModifiedMs = if (hasThumbnail) 1_700_000_000_000L else 0L,
        metadata = if (exists && !corruptHeader) {
            XsavSlotMetadata(
                formatVersion = 3,
                titleId = if (titleMismatch) "4D5309C9" else "545407F2",
                savedTimestampUnix = 1_700_000_000L,
                totalSizeBytes = 4096L,
                relocatableJitStacks = true,
                buildTag = "w7",
            )
        } else {
            null
        },
        corruptHeader = corruptHeader,
        titleMismatch = titleMismatch,
    )

    private fun sixSlots(occupiedIndices: Set<Int> = setOf(0, 1)): List<SaveStateSlot> =
        (0 until SaveStateRepository.SLOT_COUNT).map { idx ->
            fakeSlot(index = idx, exists = idx in occupiedIndices, hasThumbnail = idx in occupiedIndices)
        }

    @Test fun moveGridNavigatesLandscape3x2AndPortrait2x3WithinBounds() {
        val base = SaveStatesUiState(
            titleId = "545407F2",
            slots = sixSlots(),
            selectedSlot = 0,
            canSaveStatus = SaveStateOpStatus.OK,
        )

        // Landscape 3x2: [0,1,2] / [3,4,5]
        assertEquals(0, base.moveGrid(-1, 0, columns = 3).selectedSlot)
        assertEquals(0, base.moveGrid(0, -1, columns = 3).selectedSlot)
        assertEquals(1, base.moveGrid(1, 0, columns = 3).selectedSlot)
        assertEquals(2, base.selectSlot(1).moveGrid(1, 0, columns = 3).selectedSlot)
        assertEquals(2, base.selectSlot(2).moveGrid(1, 0, columns = 3).selectedSlot)
        assertEquals(3, base.moveGrid(0, 1, columns = 3).selectedSlot)
        assertEquals(5, base.selectSlot(2).moveGrid(0, 1, columns = 3).selectedSlot)
        assertEquals(5, base.selectSlot(5).moveGrid(0, 1, columns = 3).selectedSlot)
        assertEquals(4, base.selectSlot(5).moveGrid(-1, 0, columns = 3).selectedSlot)
        assertEquals(1, base.selectSlot(4).moveGrid(0, -1, columns = 3).selectedSlot)

        // Portrait 2x3: [0,1] / [2,3] / [4,5]
        assertEquals(1, base.moveGrid(1, 0, columns = 2).selectedSlot)
        assertEquals(1, base.selectSlot(1).moveGrid(1, 0, columns = 2).selectedSlot)
        assertEquals(2, base.moveGrid(0, 1, columns = 2).selectedSlot)
        assertEquals(4, base.selectSlot(2).moveGrid(0, 1, columns = 2).selectedSlot)
        assertEquals(5, base.selectSlot(4).moveGrid(1, 0, columns = 2).selectedSlot)
        assertEquals(5, base.selectSlot(5).moveGrid(0, 1, columns = 2).selectedSlot)
        assertEquals(3, base.selectSlot(5).moveGrid(0, -1, columns = 2).selectedSlot)
        assertEquals(2, base.selectSlot(3).moveGrid(-1, 0, columns = 2).selectedSlot)
    }

    @Test fun unsupportedResolutionScaleDisablesSaveLoadUndoWhileKeepingDeleteAvailable() {
        val state = SaveStatesUiState(
            titleId = "545407F2",
            slots = sixSlots(occupiedIndices = setOf(1)),
            selectedSlot = 1,
            canSaveStatus = SaveStateOpStatus.UNSUPPORTED_RESOLUTION_SCALE,
            hasUndo = true,
        )

        assertFalse(state.canSaveAndLoad)
        assertFalse(state.canSaveSelected)
        assertFalse(state.canLoadSelected)
        assertFalse(state.canUndoNow)
        assertTrue(state.canDeleteSelected)

        // Empty slot cannot be deleted even under resolution guard
        val emptySelected = state.selectSlot(2)
        assertFalse(emptySelected.canDeleteSelected)
    }

    @Test fun undoVisibilityRequiresHasUndoReadyStatusNotBusyAndTitleId() {
        val ready = SaveStatesUiState(
            titleId = "545407F2",
            slots = sixSlots(),
            canSaveStatus = SaveStateOpStatus.OK,
            hasUndo = true,
        )
        assertTrue(ready.canUndoNow)
        assertFalse(ready.copy(hasUndo = false).canUndoNow)
        assertFalse(ready.copy(canSaveStatus = SaveStateOpStatus.NOT_READY).canUndoNow)
        assertFalse(ready.copy(canSaveStatus = SaveStateOpStatus.UNSUPPORTED_RESOLUTION_SCALE).canUndoNow)
        assertFalse(ready.copy(titleId = null).canUndoNow)
        assertFalse(ready.copy(busy = SaveStateBusyOp(SaveStateBusyKind.LOADING, 0)).canUndoNow)
    }

    @Test fun busyLockDisablesAllActionsAndTurnsNavigationIntoNoOp() {
        val busy = SaveStatesUiState(
            titleId = "545407F2",
            slots = sixSlots(occupiedIndices = setOf(0, 1)),
            selectedSlot = 1,
            canSaveStatus = SaveStateOpStatus.OK,
            hasUndo = true,
            busy = SaveStateBusyOp(SaveStateBusyKind.SAVING, 1),
        )

        assertTrue(busy.isBusy)
        assertFalse(busy.canSaveAndLoad)
        assertFalse(busy.canSaveSelected)
        assertFalse(busy.canLoadSelected)
        assertFalse(busy.canDeleteSelected)
        assertFalse(busy.canUndoNow)

        assertEquals(busy, busy.moveGrid(1, 0, columns = 3))
        assertEquals(busy, busy.selectSlot(0))
        assertEquals(busy, busy.askDeleteSelected())
        val busyConfirm = busy.copy(confirmDeleteSlot = 1)
        assertEquals(busyConfirm, busyConfirm.moveConfirm(1))
    }

    @Test fun deleteConfirmationDefaultsSafelyToCancelAndPreservesSelection() {
        val state = SaveStatesUiState(
            titleId = "545407F2",
            slots = sixSlots(occupiedIndices = setOf(2)),
            selectedSlot = 2,
            canSaveStatus = SaveStateOpStatus.OK,
        )

        // Empty slot ignores askDeleteSelected
        assertEquals(state.selectSlot(0), state.selectSlot(0).askDeleteSelected())

        val asking = state.askDeleteSelected()
        assertTrue(asking.isConfirmingDelete)
        assertEquals(2, asking.confirmDeleteSlot)
        assertEquals(0, asking.confirmDeleteButton) // Cancel safe default

        // Grid moves are blocked while confirming delete
        assertEquals(asking, asking.moveGrid(1, 0, columns = 3))
        assertEquals(asking, asking.selectSlot(0))

        // Confirm buttons toggle cleanly between Cancel (0) and Delete (1)
        val onDelete = asking.moveConfirm(1)
        assertEquals(1, onDelete.confirmDeleteButton)
        assertEquals(1, onDelete.moveConfirm(1).confirmDeleteButton)
        val backToCancel = onDelete.moveConfirm(-1)
        assertEquals(0, backToCancel.confirmDeleteButton)

        // Cancel clears prompt without changing selectedSlot
        val cancelled = onDelete.cancelDelete()
        assertFalse(cancelled.isConfirmingDelete)
        assertNull(cancelled.confirmDeleteSlot)
        assertEquals(0, cancelled.confirmDeleteButton)
        assertEquals(2, cancelled.selectedSlot)
    }

    @Test fun corruptAndWrongGameSlotsBlockLoadButAllowOverwriteSaveAndDelete() {
        val slots = listOf(
            fakeSlot(0, exists = true, corruptHeader = true),
            fakeSlot(1, exists = true, titleMismatch = true),
            fakeSlot(2, exists = false, hasThumbnail = true), // orphan thumbnail
            fakeSlot(3),
            fakeSlot(4),
            fakeSlot(5),
        )
        val base = SaveStatesUiState(
            titleId = "545407F2",
            slots = slots,
            selectedSlot = 0,
            canSaveStatus = SaveStateOpStatus.OK,
        )

        // Corrupt slot: cannot load, can overwrite save & delete
        assertFalse(base.canLoadSelected)
        assertTrue(base.canSaveSelected)
        assertTrue(base.canDeleteSelected)

        // Title mismatch slot: cannot load, can overwrite save & delete
        val mismatch = base.selectSlot(1)
        assertFalse(mismatch.canLoadSelected)
        assertTrue(mismatch.canSaveSelected)
        assertTrue(mismatch.canDeleteSelected)

        // Orphan thumbnail slot: cannot load, can delete to clean orphan
        val orphan = base.selectSlot(2)
        assertFalse(orphan.canLoadSelected)
        assertTrue(orphan.canSaveSelected)
        assertTrue(orphan.canDeleteSelected)
    }
}
