@file:OptIn(androidx.compose.foundation.ExperimentalFoundationApi::class)

package xendroid.compose.ui.ingame

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.compositeOver
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil.compose.AsyncImage
import coil.request.CachePolicy
import coil.request.ImageRequest
import java.text.DateFormat
import java.util.Date
import xendroid.compose.R
import xendroid.compose.savestate.SaveStateBanner
import xendroid.compose.savestate.SaveStateBusyKind
import xendroid.compose.savestate.SaveStateBusyOp
import xendroid.compose.savestate.SaveStateOpStatus
import xendroid.compose.savestate.SaveStateRepository
import xendroid.compose.savestate.SaveStateSlot
import xendroid.compose.savestate.SaveStateStatusMapper
import xendroid.compose.savestate.SaveStatesUiState
import xendroid.compose.ui.design.CHints
import xendroid.compose.ui.design.LocalSwapConfirm
import xendroid.compose.ui.design.Xd
import xendroid.compose.ui.design.XdButton
import xendroid.compose.ui.design.XdButtonKind
import xendroid.compose.ui.design.XdButtonSize
import xendroid.compose.ui.design.XdHint
import xendroid.compose.ui.design.XdIconButton
import xendroid.compose.ui.design.XdIcons
import xendroid.compose.ui.design.XdText
import xendroid.compose.ui.panel.GuestPanelOption

/**
 * In-window PPSSPP-style save states overlay built over the `Xd` design system.
 *
 * Never spawns a platform modal window so the host `Activity` keeps window focus and avoids
 * focus-loss pauses over the Vulkan `SurfaceView`. Hardware navigation (D-pad, stick, hat axes,
 * and buttons) is driven by [EmulatorHostActivity] through [SaveStatesUiState].
 */
@Composable
fun SaveStatesOverlay(
    state: SaveStatesUiState,
    onSelectSlot: (Int) -> Unit,
    onSave: () -> Unit,
    onLoad: () -> Unit,
    onUndo: () -> Unit,
    onAskDelete: () -> Unit,
    onCancelDelete: () -> Unit,
    onConfirmDelete: () -> Unit,
    onClose: () -> Unit,
    onColumnsChanged: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val c = Xd.colors
    val controller = Xd.controller
    BoxWithConstraints(
        modifier
            .fillMaxSize()
            .background(Color.Black.copy(alpha = 0.65f))
            .pointerInput(Unit) { awaitPointerEventScope { while (true) awaitPointerEvent() } },
        contentAlignment = Alignment.Center,
    ) {
        val landscape = maxWidth >= maxHeight
        val columns = if (landscape) 3 else 2
        val short = maxHeight < 420.dp
        LaunchedEffect(columns) { onColumnsChanged(columns) }

        val scrollState = rememberScrollState()
        val selectedCardRequester = remember(columns) { BringIntoViewRequester() }
        LaunchedEffect(state.selectedSlot, columns, state.slots.size) {
            if (state.slots.isNotEmpty()) {
                withFrameNanos { }
                selectedCardRequester.bringIntoView()
            }
        }

        val panelShape = RoundedCornerShape(20.dp)
        val panelModifier = if (landscape) {
            Modifier
                .windowInsetsPadding(WindowInsets.safeDrawing)
                .widthIn(max = 920.dp)
                .fillMaxWidth(0.94f)
                .fillMaxHeight(0.92f)
        } else {
            Modifier
                .windowInsetsPadding(WindowInsets.safeDrawing)
                .widthIn(max = 560.dp)
                .fillMaxWidth(0.94f)
                .fillMaxHeight(0.90f)
        }

        Box(
            panelModifier
                .clip(panelShape)
                .background(c.solid(c.sheet))
                .border(1.dp, c.line, panelShape),
        ) {
            Column(
                Modifier
                    .fillMaxSize()
                    .padding(horizontal = if (short) 12.dp else 16.dp, vertical = if (short) 10.dp else 14.dp),
                verticalArrangement = Arrangement.spacedBy(if (short) 8.dp else 10.dp),
            ) {
                SaveStatesHeader(
                    state = state,
                    short = short,
                    onUndo = onUndo,
                    onClose = onClose,
                )

                val showGuardBanner = state.canSaveStatus != SaveStateOpStatus.OK &&
                    state.busy?.kind != SaveStateBusyKind.REFRESHING
                if (showGuardBanner) {
                    SaveStatesGuardBanner(status = state.canSaveStatus)
                }

                state.banner?.let { banner ->
                    SaveStatesFeedbackBanner(banner = banner)
                }

                if (state.slots.isEmpty()) {
                    Box(Modifier.weight(1f).fillMaxWidth())
                } else {
                    Column(
                        Modifier
                            .weight(1f)
                            .fillMaxWidth()
                            .verticalScroll(scrollState),
                        verticalArrangement = Arrangement.spacedBy(if (short) 8.dp else 10.dp),
                    ) {
                        val rows = state.slots.chunked(columns)
                        rows.forEachIndexed { rowIdx, rowSlots ->
                            Row(
                                Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(if (short) 8.dp else 10.dp),
                            ) {
                                rowSlots.forEachIndexed { colIdx, slot ->
                                    val gridIndex = rowIdx * columns + colIdx
                                    val isSelected = gridIndex == state.selectedSlot
                                    SaveStateSlotCard(
                                        slot = slot,
                                        selected = isSelected,
                                        enabled = !state.isBusy && !state.isConfirmingDelete,
                                        compact = short,
                                        onClick = { onSelectSlot(gridIndex) },
                                        modifier = Modifier
                                            .weight(1f)
                                            .then(
                                                if (isSelected) Modifier.bringIntoViewRequester(selectedCardRequester)
                                                else Modifier,
                                            ),
                                    )
                                }
                                repeat(columns - rowSlots.size) {
                                    Spacer(Modifier.weight(1f))
                                }
                            }
                        }
                    }
                }

                SaveStatesActionBar(
                    state = state,
                    short = short,
                    controller = controller,
                    onSave = onSave,
                    onLoad = onLoad,
                    onUndo = onUndo,
                    onAskDelete = onAskDelete,
                    onClose = onClose,
                )
            }

            if (state.confirmDeleteSlot != null && !state.isBusy) {
                SaveStateDeleteConfirmOverlay(
                    slotIndex = state.confirmDeleteSlot,
                    selectedButton = state.confirmDeleteButton,
                    onCancel = onCancelDelete,
                    onConfirm = onConfirmDelete,
                )
            }

            state.busy?.let { busy ->
                SaveStateBusyOverlay(busy = busy)
            }
        }
    }
}

@Composable
private fun SaveStatesHeader(
    state: SaveStatesUiState,
    short: Boolean,
    onUndo: () -> Unit,
    onClose: () -> Unit,
) {
    val c = Xd.colors
    Row(
        Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Box(
            Modifier
                .size(if (short) 34.dp else 38.dp)
                .clip(RoundedCornerShape(10.dp))
                .background(c.acc.copy(alpha = 0.14f)),
            contentAlignment = Alignment.Center,
        ) {
            Icon(XdIcons.save, null, Modifier.size(if (short) 18.dp else 20.dp), tint = c.acc)
        }
        Column(Modifier.weight(1f)) {
            Text(
                text = stringResource(R.string.savestate_title),
                style = if (short) XdText.h1 else XdText.h2,
                color = c.fg,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            val subtitle = listOfNotNull(
                state.gameName?.takeIf { it.isNotBlank() },
                state.titleId?.takeIf { it.isNotBlank() },
            ).joinToString(" · ")
            if (subtitle.isNotEmpty()) {
                Text(
                    text = subtitle,
                    style = XdText.small,
                    color = c.fg3,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
        if (state.hasUndo) {
            XdButton(
                text = stringResource(R.string.savestate_action_undo),
                onClick = onUndo,
                kind = XdButtonKind.SECONDARY,
                size = XdButtonSize.SM,
                icon = XdIcons.reset,
                enabled = state.canUndoNow,
            )
        }
        XdIconButton(
            icon = XdIcons.x,
            contentDescription = stringResource(R.string.xd_close),
            onClick = onClose,
            enabled = !state.isBusy,
            size = if (short) 34.dp else 38.dp,
        )
    }
}

@Composable
private fun SaveStatesGuardBanner(status: SaveStateOpStatus) {
    val c = Xd.colors
    val shape = RoundedCornerShape(12.dp)
    Row(
        Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(c.warn.copy(alpha = 0.14f))
            .border(1.dp, c.warn.copy(alpha = 0.6f), shape)
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Icon(XdIcons.warn, null, Modifier.size(16.dp), tint = c.warn)
        Text(
            text = stringResource(SaveStateStatusMapper.errorMessageRes(status)),
            style = XdText.note,
            color = c.warn,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
private fun SaveStatesFeedbackBanner(banner: SaveStateBanner) {
    val c = Xd.colors
    val shape = RoundedCornerShape(12.dp)
    val bg = if (banner.isError) c.nothing.copy(alpha = 0.16f) else c.ok.copy(alpha = 0.14f)
    val border = if (banner.isError) c.nothing.copy(alpha = 0.55f) else c.ok.copy(alpha = 0.55f)
    val fg = if (banner.isError) c.errText else c.ok
    val icon = if (banner.isError) XdIcons.alert else XdIcons.checkCircle
    val message = if (banner.arg != null) {
        stringResource(banner.messageRes, banner.arg)
    } else {
        stringResource(banner.messageRes)
    }
    Row(
        Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(bg)
            .border(1.dp, border, shape)
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Icon(icon, null, Modifier.size(16.dp), tint = fg)
        Text(
            text = message,
            style = XdText.note,
            color = fg,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
private fun SaveStateSlotCard(
    slot: SaveStateSlot,
    selected: Boolean,
    enabled: Boolean,
    compact: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val c = Xd.colors
    val shape = RoundedCornerShape(14.dp)
    val bg = if (selected) c.acc.copy(alpha = 0.16f).compositeOver(c.solid(c.s1)) else c.s1
    val borderColor = if (selected) c.acc else c.line
    val borderWidth = if (selected) 2.dp else 1.dp

    Column(
        modifier
            .semantics(mergeDescendants = true) { this.selected = selected }
            .clip(shape)
            .background(bg)
            .border(borderWidth, borderColor, shape)
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .alpha(if (enabled) 1f else 0.7f)
            .padding(if (compact) 6.dp else 8.dp),
        verticalArrangement = Arrangement.spacedBy(if (compact) 5.dp else 6.dp),
    ) {
        val previewShape = RoundedCornerShape(9.dp)
        Box(
            Modifier
                .fillMaxWidth()
                .aspectRatio(16f / 9f)
                .clip(previewShape)
                .background(if (slot.exists) c.s2 else c.solid(c.bg).copy(alpha = 0.6f))
                .then(if (!slot.exists) Modifier.border(1.dp, c.line2, previewShape) else Modifier),
            contentAlignment = Alignment.Center,
        ) {
            if (slot.hasThumbnail) {
                val ctx = LocalContext.current
                val imageRequest = remember(slot.thumbnailFile.absolutePath, slot.thumbnailLastModifiedMs) {
                    ImageRequest.Builder(ctx)
                        .data(slot.thumbnailFile)
                        .memoryCacheKey("${slot.thumbnailFile.absolutePath}:${slot.thumbnailLastModifiedMs}")
                        .diskCachePolicy(CachePolicy.DISABLED)
                        .crossfade(false)
                        .build()
                }
                AsyncImage(
                    model = imageRequest,
                    contentDescription = null,
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Crop,
                )
            } else if (slot.exists) {
                Icon(XdIcons.image, null, Modifier.size(26.dp), tint = c.fg3)
            } else {
                Text(
                    text = stringResource(R.string.savestate_empty),
                    style = XdText.small,
                    color = c.fg3,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }

            SlotLabelPill(
                text = saveStateSlotLabelRes(slot.index),
                accent = slot.isQuickSlot,
                modifier = Modifier.align(Alignment.TopStart).padding(6.dp),
            )

            if (slot.exists) {
                SlotStatusPill(
                    slot = slot,
                    modifier = Modifier.align(Alignment.TopEnd).padding(6.dp),
                )
            }
        }

        if (slot.exists) {
            val timestamp = remember(slot.effectiveTimestampMs) {
                if (slot.effectiveTimestampMs > 0L) {
                    DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.SHORT)
                        .format(Date(slot.effectiveTimestampMs))
                } else {
                    null
                }
            }
            val sizeText = remember(slot.fileSizeBytes) {
                SaveStateRepository.formatSlotSize(slot.fileSizeBytes)
            }
            val footer = if (timestamp != null) {
                stringResource(R.string.savestate_meta_line, timestamp, sizeText)
            } else {
                sizeText
            }
            Text(
                text = footer,
                style = XdText.tiny,
                color = if (selected) c.fg else c.fg2,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        } else {
            Text(
                text = stringResource(R.string.savestate_empty),
                style = XdText.tiny,
                color = c.fg3,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@Composable
private fun SlotLabelPill(
    text: String,
    accent: Boolean,
    modifier: Modifier = Modifier,
) {
    val c = Xd.colors
    val bg = if (accent) c.acc.copy(alpha = 0.92f) else Color.Black.copy(alpha = 0.72f)
    val fg = if (accent) c.onAcc else c.fg
    Box(
        modifier
            .clip(RoundedCornerShape(6.dp))
            .background(bg)
            .padding(horizontal = 6.dp, vertical = 2.dp),
    ) {
        Text(
            text = text,
            style = XdText.tiny.copy(fontSize = 10.5.sp, fontWeight = FontWeight.Bold),
            color = fg,
            maxLines = 1,
        )
    }
}

@Composable
private fun SlotStatusPill(
    slot: SaveStateSlot,
    modifier: Modifier = Modifier,
) {
    val c = Xd.colors
    val meta = slot.metadata
    val (label, bg, fg) = when {
        slot.corruptHeader -> Triple(
            stringResource(R.string.savestate_badge_corrupt),
            Color(0xD63A0B0E),
            c.errText,
        )
        slot.titleMismatch -> Triple(
            stringResource(R.string.savestate_badge_wrong_game),
            Color(0xD63A0B0E),
            c.errText,
        )
        meta?.relocatableJitStacks == true -> Triple(
            stringResource(R.string.savestate_badge_cold_ok, meta.formatVersion),
            Color(0xD60C2A12),
            c.ok,
        )
        meta != null -> Triple(
            stringResource(R.string.savestate_badge_session_only, meta.formatVersion),
            Color(0xD6332609),
            c.warn,
        )
        else -> return
    }
    Box(
        modifier
            .clip(RoundedCornerShape(6.dp))
            .background(bg)
            .padding(horizontal = 6.dp, vertical = 2.dp),
    ) {
        Text(
            text = label,
            style = XdText.tiny.copy(fontSize = 10.sp, fontWeight = FontWeight.SemiBold),
            color = fg,
            maxLines = 1,
        )
    }
}

@Composable
private fun SaveStatesActionBar(
    state: SaveStatesUiState,
    short: Boolean,
    controller: Boolean,
    onSave: () -> Unit,
    onLoad: () -> Unit,
    onUndo: () -> Unit,
    onAskDelete: () -> Unit,
    onClose: () -> Unit,
) {
    val buttonSize = if (short) XdButtonSize.SM else XdButtonSize.MD
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            XdButton(
                text = stringResource(R.string.savestate_action_save),
                onClick = onSave,
                kind = XdButtonKind.PRIMARY,
                size = buttonSize,
                icon = XdIcons.save,
                enabled = state.canSaveSelected,
                modifier = Modifier.weight(1f),
            )
            XdButton(
                text = stringResource(R.string.savestate_action_load),
                onClick = onLoad,
                kind = XdButtonKind.SECONDARY,
                size = buttonSize,
                icon = XdIcons.play,
                enabled = state.canLoadSelected,
                modifier = Modifier.weight(1f),
            )
            XdButton(
                text = stringResource(R.string.savestate_action_delete),
                onClick = onAskDelete,
                kind = XdButtonKind.DANGER,
                size = buttonSize,
                icon = XdIcons.trash,
                enabled = state.canDeleteSelected,
            )
        }
        if (controller) {
            val swap = LocalSwapConfirm.current
            val confirmGlyph = if (swap) "B" else "A"
            val backGlyph = if (swap) "A" else "B"
            val hints = buildList {
                when {
                    state.canLoadSelected -> add(XdHint(confirmGlyph, stringResource(R.string.savestate_hint_load), onLoad))
                    state.canSaveSelected -> add(XdHint(confirmGlyph, stringResource(R.string.savestate_hint_save), onSave))
                }
                if (state.canSaveSelected) {
                    add(XdHint("X", stringResource(R.string.savestate_hint_save), onSave))
                }
                if (state.canUndoNow) {
                    add(XdHint("Y", stringResource(R.string.savestate_hint_undo), onUndo))
                }
                if (state.canDeleteSelected) {
                    add(XdHint("RB", stringResource(R.string.savestate_hint_delete), onAskDelete))
                }
                add(XdHint(backGlyph, stringResource(R.string.xd_hint_back), onClose))
            }
            CHints(hints, Modifier.clip(RoundedCornerShape(12.dp)), scrim = false)
        }
    }
}

@Composable
private fun SaveStateDeleteConfirmOverlay(
    slotIndex: Int,
    selectedButton: Int,
    onCancel: () -> Unit,
    onConfirm: () -> Unit,
) {
    val c = Xd.colors
    val cardShape = RoundedCornerShape(16.dp)
    Box(
        Modifier
            .fillMaxSize()
            .background(Color.Black.copy(alpha = 0.68f))
            .pointerInput(Unit) { awaitPointerEventScope { while (true) awaitPointerEvent() } },
        contentAlignment = Alignment.Center,
    ) {
        Column(
            Modifier
                .widthIn(max = 380.dp)
                .fillMaxWidth(0.88f)
                .clip(cardShape)
                .background(c.solid(c.sheet))
                .border(1.dp, c.line2, cardShape)
                .padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text(
                text = stringResource(R.string.savestate_delete_title, saveStateSlotLabelRes(slotIndex)),
                style = XdText.h2,
                color = c.fg,
            )
            Text(
                text = stringResource(R.string.savestate_delete_body),
                style = XdText.bodySm,
                color = c.fg2,
            )
            GuestPanelOption(
                label = stringResource(R.string.menu_cancel),
                selected = selectedButton == 0,
                onClick = onCancel,
                modifier = Modifier.padding(top = 4.dp),
            )
            GuestPanelOption(
                label = stringResource(R.string.savestate_action_delete),
                selected = selectedButton == 1,
                onClick = onConfirm,
                danger = true,
            )
        }
    }
}

@Composable
private fun SaveStateBusyOverlay(busy: SaveStateBusyOp) {
    val c = Xd.colors
    val cardShape = RoundedCornerShape(14.dp)
    val labelRes = when (busy.kind) {
        SaveStateBusyKind.REFRESHING -> R.string.savestate_busy_refreshing
        SaveStateBusyKind.SAVING -> R.string.savestate_busy_saving
        SaveStateBusyKind.LOADING -> R.string.savestate_busy_loading
        SaveStateBusyKind.UNDOING -> R.string.savestate_busy_undoing
        SaveStateBusyKind.DELETING -> R.string.savestate_busy_deleting
    }
    Box(
        Modifier
            .fillMaxSize()
            .background(Color.Black.copy(alpha = 0.58f))
            .pointerInput(Unit) { awaitPointerEventScope { while (true) awaitPointerEvent() } },
        contentAlignment = Alignment.Center,
    ) {
        Row(
            Modifier
                .clip(cardShape)
                .background(c.solid(c.s2))
                .border(1.dp, c.line2, cardShape)
                .padding(horizontal = 20.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            CircularProgressIndicator(
                modifier = Modifier.size(24.dp),
                color = c.acc,
                strokeWidth = 2.8.dp,
            )
            Text(
                text = stringResource(labelRes),
                style = XdText.label,
                color = c.fg,
            )
        }
    }
}

@Composable
private fun saveStateSlotLabelRes(slotIndex: Int): String =
    if (slotIndex == SaveStateRepository.QUICK_SLOT_INDEX) {
        stringResource(R.string.savestate_slot_quick)
    } else {
        stringResource(R.string.savestate_slot_numbered, slotIndex)
    }
