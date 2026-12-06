package xendroid.compose.savestate

import androidx.annotation.StringRes
import java.io.File
import java.io.FileOutputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.Locale
import xendroid.compose.R

/** Header-only metadata read from an `.xsav` snapshot file. */
data class XsavSlotMetadata(
    val formatVersion: Int,
    val titleId: String?,
    val savedTimestampUnix: Long,
    val totalSizeBytes: Long,
    val relocatableJitStacks: Boolean,
    val buildTag: String,
)

/** Pure injectable hook for reading `.xsav` headers without coupling JVM tests to JNI. */
fun interface MetadataReader {
    fun read(xsavFile: File): XsavSlotMetadata?
}

/** Resolved, path-contained file targets for a single save-state slot (`0..5`). */
data class SlotFiles(
    val slotIndex: Int,
    val titleDir: File,
    val xsavFile: File,
    val thumbnailFile: File,
    val xsavTempFile: File,
    val thumbnailTempFile: File,
)

/** Snapshot of one save-state slot (`0` = Quick/Auto, `1..5` = manual slots). */
data class SaveStateSlot(
    val index: Int,
    val isQuickSlot: Boolean,
    val xsavFile: File,
    val thumbnailFile: File,
    val exists: Boolean,
    val fileSizeBytes: Long,
    val fileLastModifiedMs: Long,
    val hasThumbnail: Boolean,
    val thumbnailLastModifiedMs: Long,
    val metadata: XsavSlotMetadata?,
    val corruptHeader: Boolean,
    val titleMismatch: Boolean,
) {
    val effectiveTimestampMs: Long
        get() = metadata?.savedTimestampUnix?.takeIf { it > 0L }?.times(1000L)
            ?: fileLastModifiedMs

    val loadable: Boolean
        get() = exists && !corruptHeader && !titleMismatch
}

enum class SaveStateSortOrder { SLOT_INDEX, MOST_RECENT }

/** Pure Kotlin mirror of native `xe::Emulator::XsavOpStatus` (`0..8`). */
enum class SaveStateOpStatus(val code: Int) {
    OK(0),
    NOT_READY(1),
    INVALID_PATH(2),
    UNSUPPORTED_RESOLUTION_SCALE(3),
    TITLE_MISMATCH(4),
    CORRUPT_OR_TRUNCATED(5),
    UNRELOCATABLE_COLD_START(6),
    AUDIO_PAUSE_TIMEOUT(7),
    IO_OR_INTERNAL_ERROR(8);

    val isOk: Boolean get() = this == OK

    companion object {
        fun fromCode(code: Int): SaveStateOpStatus =
            entries.firstOrNull { it.code == code } ?: IO_OR_INTERNAL_ERROR
    }
}

enum class SaveStateOpKind { SAVE, LOAD, UNDO }

object SaveStateStatusMapper {
    @StringRes
    fun errorMessageRes(status: SaveStateOpStatus): Int = when (status) {
        SaveStateOpStatus.OK -> R.string.savestate_ok_undone
        SaveStateOpStatus.NOT_READY -> R.string.savestate_err_not_ready
        SaveStateOpStatus.INVALID_PATH -> R.string.savestate_err_invalid_path
        SaveStateOpStatus.UNSUPPORTED_RESOLUTION_SCALE -> R.string.savestate_err_res_scale
        SaveStateOpStatus.TITLE_MISMATCH -> R.string.savestate_err_title_mismatch
        SaveStateOpStatus.CORRUPT_OR_TRUNCATED -> R.string.savestate_err_corrupt
        SaveStateOpStatus.UNRELOCATABLE_COLD_START -> R.string.savestate_err_unrelocatable
        SaveStateOpStatus.AUDIO_PAUSE_TIMEOUT -> R.string.savestate_err_audio_timeout
        SaveStateOpStatus.IO_OR_INTERNAL_ERROR -> R.string.savestate_err_io
    }

    @StringRes
    fun messageRes(status: SaveStateOpStatus, opKind: SaveStateOpKind): Int = when (status) {
        SaveStateOpStatus.OK -> when (opKind) {
            SaveStateOpKind.SAVE -> R.string.savestate_ok_saved
            SaveStateOpKind.LOAD -> R.string.savestate_ok_loaded
            SaveStateOpKind.UNDO -> R.string.savestate_ok_undone
        }
        else -> errorMessageRes(status)
    }
}

/**
 * Pure storage & domain layer for per-title XSAV v3 save states under
 * `<storageRoot>/savestates/<TITLE_ID>/slot_<N>.{xsav,webp}`.
 *
 * All filesystem operations are blocking and MUST be called off the main thread (`Dispatchers.IO`).
 */
class SaveStateRepository(
    private val storageRoot: File,
    private val metadataReader: MetadataReader = MetadataReader { null },
) {
    companion object {
        const val SAVESTATES_DIR_NAME = "savestates"
        const val SLOT_COUNT = 6
        const val QUICK_SLOT_INDEX = 0
        const val THUMBNAIL_WIDTH = 320
        const val THUMBNAIL_HEIGHT = 180

        private val TITLE_ID_REGEX = Regex("^[0-9A-F]{8}$")

        fun normalizeTitleId(raw: String?): String? {
            val cleaned = raw?.trim()?.uppercase(Locale.US) ?: return null
            return if (TITLE_ID_REGEX.matches(cleaned)) cleaned else null
        }

        fun formatSlotSize(bytes: Long): String {
            if (bytes <= 0L) return "0 B"
            if (bytes < 1024L) return "$bytes B"
            val kibRounded = (bytes + 512L) / 1024L
            if (kibRounded < 1024L) return "$kibRounded KiB"
            val mib = bytes / (1024.0 * 1024.0)
            if (mib < 1024.0) return String.format(Locale.US, "%.1f MiB", mib)
            val gib = bytes / (1024.0 * 1024.0 * 1024.0)
            return String.format(Locale.US, "%.2f GiB", gib)
        }
    }

    private fun canonicalSavestatesRoot(): File {
        val root = File(storageRoot, SAVESTATES_DIR_NAME)
        return runCatching { root.canonicalFile }
            .getOrElse { root.toPath().toAbsolutePath().normalize().toFile() }
    }

    /**
     * Resolves canonical slot paths for [titleId] and [slotIndex] (`0..5`), enforcing strict
     * title ID format, slot index bounds, extensions (`.xsav`/`.webp`), and containment under
     * `<storageRoot>/savestates/`.
     */
    fun resolveSlotFiles(titleId: String?, slotIndex: Int): SlotFiles? {
        val normalized = normalizeTitleId(titleId) ?: return null
        if (slotIndex !in 0 until SLOT_COUNT) return null

        val root = canonicalSavestatesRoot()
        val rootPath = root.toPath().toAbsolutePath().normalize()
        val titleDir = File(root, normalized)
        val xsavFile = File(titleDir, "slot_${slotIndex}.xsav")
        val thumbnailFile = File(titleDir, "slot_${slotIndex}.webp")
        val xsavTempFile = File(titleDir, "slot_${slotIndex}.xsav.tmp")
        val thumbnailTempFile = File(titleDir, "slot_${slotIndex}.webp.tmp")

        val titlePath = titleDir.toPath().toAbsolutePath().normalize()
        val xsavPath = xsavFile.toPath().toAbsolutePath().normalize()
        val thumbPath = thumbnailFile.toPath().toAbsolutePath().normalize()
        val xsavTmpPath = xsavTempFile.toPath().toAbsolutePath().normalize()
        val thumbTmpPath = thumbnailTempFile.toPath().toAbsolutePath().normalize()

        if (titlePath.parent != rootPath) return null
        if (!xsavPath.startsWith(titlePath) || !thumbPath.startsWith(titlePath)) return null
        if (!xsavTmpPath.startsWith(titlePath) || !thumbTmpPath.startsWith(titlePath)) return null
        if (!xsavFile.name.endsWith(".xsav") || !thumbnailFile.name.endsWith(".webp")) return null

        return SlotFiles(
            slotIndex = slotIndex,
            titleDir = titleDir,
            xsavFile = xsavFile,
            thumbnailFile = thumbnailFile,
            xsavTempFile = xsavTempFile,
            thumbnailTempFile = thumbnailTempFile,
        )
    }

    /** Resolves [SlotFiles] and ensures `<storageRoot>/savestates/<TITLE_ID>` exists. */
    fun prepareSaveTarget(titleId: String?, slotIndex: Int): SlotFiles? {
        val files = resolveSlotFiles(titleId, slotIndex) ?: return null
        if (!files.titleDir.isDirectory && !files.titleDir.mkdirs() && !files.titleDir.isDirectory) {
            return null
        }
        return files
    }

    /** Enumerates all 6 slots (`0..5`) for [titleId] in the requested [sortOrder]. */
    fun listSlots(
        titleId: String?,
        sortOrder: SaveStateSortOrder = SaveStateSortOrder.SLOT_INDEX,
    ): List<SaveStateSlot> {
        val normalized = normalizeTitleId(titleId) ?: return emptyList()
        val slots = ArrayList<SaveStateSlot>(SLOT_COUNT)
        for (index in 0 until SLOT_COUNT) {
            val files = resolveSlotFiles(normalized, index) ?: return emptyList()
            val exists = files.xsavFile.isFile
            val fileSize = if (exists) files.xsavFile.length().coerceAtLeast(0L) else 0L
            val fileLastMod = if (exists) files.xsavFile.lastModified() else 0L
            val hasThumb = files.thumbnailFile.isFile && files.thumbnailFile.length() > 0L
            val thumbLastMod = if (hasThumb) files.thumbnailFile.lastModified() else 0L
            val metadata = if (exists) runCatching { metadataReader.read(files.xsavFile) }.getOrNull() else null
            val corruptHeader = exists && metadata == null
            val metaTitle = metadata?.titleId
                ?.takeIf { it.isNotBlank() }
                ?.let { normalizeTitleId(it) ?: it.trim().uppercase(Locale.US) }
            val titleMismatch = metadata != null && metaTitle != null && metaTitle != normalized

            slots += SaveStateSlot(
                index = index,
                isQuickSlot = index == QUICK_SLOT_INDEX,
                xsavFile = files.xsavFile,
                thumbnailFile = files.thumbnailFile,
                exists = exists,
                fileSizeBytes = fileSize,
                fileLastModifiedMs = fileLastMod,
                hasThumbnail = hasThumb,
                thumbnailLastModifiedMs = thumbLastMod,
                metadata = metadata,
                corruptHeader = corruptHeader,
                titleMismatch = titleMismatch,
            )
        }
        return when (sortOrder) {
            SaveStateSortOrder.SLOT_INDEX -> slots
            SaveStateSortOrder.MOST_RECENT -> slots.sortedWith(
                compareByDescending<SaveStateSlot> { it.exists }
                    .thenByDescending { if (it.exists) it.effectiveTimestampMs else Long.MIN_VALUE }
                    .thenBy { it.index },
            )
        }
    }

    /**
     * Atomically writes [webpBytes] to `slot_<N>.webp` via `slot_<N>.webp.tmp` + `fd.sync()` +
     * `ATOMIC_MOVE` (`REPLACE_EXISTING` fallback). Rejects empty payloads without altering any
     * existing thumbnail.
     */
    fun writeThumbnailAtomic(titleId: String?, slotIndex: Int, webpBytes: ByteArray): Boolean {
        if (webpBytes.isEmpty()) return false
        val files = prepareSaveTarget(titleId, slotIndex) ?: return false
        val tmp = files.thumbnailTempFile
        val dst = files.thumbnailFile
        return try {
            FileOutputStream(tmp).use { out ->
                out.write(webpBytes)
                out.flush()
                out.fd.sync()
            }
            try {
                Files.move(
                    tmp.toPath(),
                    dst.toPath(),
                    StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING,
                )
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(tmp.toPath(), dst.toPath(), StandardCopyOption.REPLACE_EXISTING)
            } catch (_: UnsupportedOperationException) {
                Files.move(tmp.toPath(), dst.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
            true
        } catch (_: Exception) {
            runCatching { tmp.delete() }
            false
        }
    }

    /** Removes only the sidecar thumbnail (and any stale `.webp.tmp`) for a slot. */
    fun deleteThumbnail(titleId: String?, slotIndex: Int): Boolean {
        val files = resolveSlotFiles(titleId, slotIndex) ?: return false
        if (files.thumbnailTempFile.exists()) runCatching { files.thumbnailTempFile.delete() }
        if (files.thumbnailFile.exists()) runCatching { files.thumbnailFile.delete() }
        return !files.thumbnailFile.exists() && !files.thumbnailTempFile.exists()
    }

    /** Deletes `.xsav`, `.webp`, and any leftover `.tmp` files for [slotIndex], including orphans. */
    fun deleteSlot(titleId: String?, slotIndex: Int): Boolean {
        val files = resolveSlotFiles(titleId, slotIndex) ?: return false
        listOf(
            files.xsavFile,
            files.thumbnailFile,
            files.xsavTempFile,
            files.thumbnailTempFile,
        ).forEach { file ->
            if (file.exists()) runCatching { file.delete() }
        }
        return !files.xsavFile.exists() &&
            !files.thumbnailFile.exists() &&
            !files.xsavTempFile.exists() &&
            !files.thumbnailTempFile.exists()
    }
}
