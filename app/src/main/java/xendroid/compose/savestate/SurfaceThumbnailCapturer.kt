package xendroid.compose.savestate

import android.graphics.Bitmap
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.PixelCopy
import android.view.SurfaceView
import java.io.ByteArrayOutputStream
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

/**
 * Hardware-downscaled `320×180` WebP thumbnail capturer over the game's Vulkan [SurfaceView].
 *
 * Captures strictly the game surface (never menus or HUD), guards API 29 (`WEBP`) vs API 30+
 * (`WEBP_LOSSY`), checks surface validity, bounds wait time with [withTimeoutOrNull], and owns
 * [Bitmap] disposal through an [AtomicBoolean] + [CompletableDeferred] handoff so a bitmap is
 * never recycled while `PixelCopy` is still writing into it.
 */
object SurfaceThumbnailCapturer {
    private const val TAG = "SaveStateThumb"

    suspend fun captureWebp(
        surfaceView: SurfaceView?,
        surfaceAvailable: Boolean,
        width: Int = SaveStateRepository.THUMBNAIL_WIDTH,
        height: Int = SaveStateRepository.THUMBNAIL_HEIGHT,
        quality: Int = 80,
        timeoutMs: Long = 1_500L,
    ): ByteArray? {
        if (surfaceView == null || !surfaceAvailable) return null
        if (width <= 0 || height <= 0 || timeoutMs <= 0L) return null

        val deferred = CompletableDeferred<Bitmap?>()
        val recycled = AtomicBoolean(false)
        var allocatedBitmap: Bitmap? = null

        fun recycleOnce(bmp: Bitmap?) {
            if (bmp != null && recycled.compareAndSet(false, true) && !bmp.isRecycled) {
                bmp.recycle()
            }
        }

        val queued = withContext(Dispatchers.Main.immediate) {
            if (!surfaceAvailable || surfaceView.width <= 0 || surfaceView.height <= 0) {
                return@withContext false
            }
            val surface = surfaceView.holder?.surface
            if (surface == null || !surface.isValid) {
                return@withContext false
            }
            val bitmap = try {
                Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            } catch (t: Throwable) {
                Log.w(TAG, "Thumbnail bitmap allocation failed (${width}x${height})", t)
                return@withContext false
            }
            allocatedBitmap = bitmap
            try {
                PixelCopy.request(
                    surfaceView,
                    bitmap,
                    { copyResult ->
                        if (copyResult == PixelCopy.SUCCESS) {
                            if (!deferred.complete(bitmap)) {
                                // Coroutine already timed out or cancelled before callback completed.
                                recycleOnce(bitmap)
                            }
                        } else {
                            Log.w(TAG, "PixelCopy failed with result $copyResult")
                            recycleOnce(bitmap)
                            deferred.complete(null)
                        }
                    },
                    Handler(Looper.getMainLooper()),
                )
                true
            } catch (e: IllegalArgumentException) {
                Log.w(TAG, "PixelCopy rejected surface", e)
                recycleOnce(bitmap)
                false
            } catch (e: RuntimeException) {
                Log.w(TAG, "PixelCopy request failed", e)
                recycleOnce(bitmap)
                false
            }
        }

        if (!queued) return null

        val captured: Bitmap? = try {
            withTimeoutOrNull(timeoutMs) { deferred.await() }
        } catch (ce: CancellationException) {
            // If PixelCopy already finished and won deferred.complete(bitmap), recycle now;
            // otherwise deferred.complete(null) succeeds and the callback will recycle once done.
            if (!deferred.complete(null)) {
                recycleOnce(allocatedBitmap)
            }
            throw ce
        }

        if (captured == null) {
            // Same atomic handoff on timeout: never recycle while RenderThread is still writing.
            if (!deferred.complete(null)) {
                recycleOnce(allocatedBitmap)
            }
            Log.w(TAG, "PixelCopy produced no thumbnail within ${timeoutMs}ms")
            return null
        }

        return try {
            withContext(Dispatchers.IO) {
                compressWebp(captured, quality.coerceIn(1, 100))
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            Log.w(TAG, "WebP thumbnail compression failed", t)
            null
        } finally {
            recycleOnce(captured)
        }
    }

    private fun compressWebp(bitmap: Bitmap, quality: Int): ByteArray? {
        if (bitmap.isRecycled) return null
        val format = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            Bitmap.CompressFormat.WEBP_LOSSY
        } else {
            @Suppress("DEPRECATION")
            Bitmap.CompressFormat.WEBP
        }
        val out = ByteArrayOutputStream(16 * 1024)
        if (!bitmap.compress(format, quality, out)) return null
        val bytes = out.toByteArray()
        return bytes.takeIf { it.isNotEmpty() }
    }
}
