package xendroid.compose.savestate

import androidx.annotation.StringRes

enum class SaveStateBusyKind { REFRESHING, SAVING, LOADING, UNDOING, DELETING }

data class SaveStateBusyOp(
    val kind: SaveStateBusyKind,
    val slotIndex: Int? = null,
)

data class SaveStateBanner(
    @StringRes val messageRes: Int,
    val arg: String? = null,
    val isError: Boolean,
)

/**
 * Pure immutable UI & controller-navigation state machine for the PPSSPP-style save states overlay.
 *
 * Drives 3×2 (landscape) and 2×3 (portrait) 2D grid navigation, guards resolution scale > 1×,
 * prevents re-entrant operations while [busy] is active, and defaults delete confirmation to
 * Cancel (`0`) to avoid accidental double-press deletion.
 */
data class SaveStatesUiState(
    val titleId: String? = null,
    val gameName: String? = null,
    val slots: List<SaveStateSlot> = emptyList(),
    val selectedSlot: Int = 0,
    val canSaveStatus: SaveStateOpStatus = SaveStateOpStatus.NOT_READY,
    val hasUndo: Boolean = false,
    val busy: SaveStateBusyOp? = null,
    val confirmDeleteSlot: Int? = null,
    val confirmDeleteButton: Int = 0, // 0 = Cancel (safe default), 1 = Delete
    val banner: SaveStateBanner? = null,
) {
    val isBusy: Boolean get() = busy != null

    val isConfirmingDelete: Boolean get() = confirmDeleteSlot != null

    val canSaveAndLoad: Boolean
        get() = titleId != null && canSaveStatus == SaveStateOpStatus.OK && !isBusy

    val canUndoNow: Boolean
        get() = canSaveAndLoad && hasUndo

    val currentSlot: SaveStateSlot?
        get() = slots.getOrNull(selectedSlot)

    val canSaveSelected: Boolean
        get() = canSaveAndLoad && currentSlot != null

    val canLoadSelected: Boolean
        get() = canSaveAndLoad && currentSlot?.loadable == true

    val canDeleteSelected: Boolean
        get() = !isBusy && titleId != null &&
            currentSlot?.let { it.exists || it.hasThumbnail } == true

    fun selectSlot(index: Int): SaveStatesUiState {
        if (isBusy || isConfirmingDelete || slots.isEmpty()) return this
        return copy(selectedSlot = index.coerceIn(0, slots.lastIndex))
    }

    /** Moves selection inside a [columns]-wide grid (`3` landscape, `2` portrait), clamped to `0..lastIndex`. */
    fun moveGrid(dx: Int, dy: Int, columns: Int): SaveStatesUiState {
        if (isBusy || isConfirmingDelete || slots.isEmpty() || columns <= 0) return this
        if (dx == 0 && dy == 0) return this
        val count = slots.size
        val rows = (count + columns - 1) / columns
        val cur = selectedSlot.coerceIn(0, count - 1)
        val curRow = cur / columns
        val curCol = cur % columns
        val nextCol = (curCol + dx).coerceIn(0, columns - 1)
        val nextRow = (curRow + dy).coerceIn(0, rows - 1)
        val target = (nextRow * columns + nextCol).coerceAtMost(count - 1)
        return copy(selectedSlot = target)
    }

    /** Opens the in-window delete confirmation with safe default focus on Cancel (`0`). */
    fun askDeleteSelected(): SaveStatesUiState {
        if (!canDeleteSelected) return this
        val slot = currentSlot ?: return this
        return copy(confirmDeleteSlot = slot.index, confirmDeleteButton = 0)
    }

    fun moveConfirm(delta: Int): SaveStatesUiState {
        if (isBusy || !isConfirmingDelete || delta == 0) return this
        return copy(confirmDeleteButton = (confirmDeleteButton + delta).coerceIn(0, 1))
    }

    fun cancelDelete(): SaveStatesUiState {
        if (!isConfirmingDelete) return this
        return copy(confirmDeleteSlot = null, confirmDeleteButton = 0)
    }
}
