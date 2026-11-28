package xendroid.compose

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.BatteryState
import android.os.BatteryManager
import android.os.Build
import android.os.Process
import android.os.SystemClock
import android.view.InputDevice
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import kotlin.math.roundToInt
import xendroid.compose.core.BatteryReadout
import xendroid.compose.core.BatteryTimeEstimate
import xendroid.compose.core.EmulatorSession
import xendroid.compose.core.presentSubmissionRate
import xendroid.compose.core.HudDetail
import xendroid.compose.core.HudMetric
import xendroid.compose.core.PerformancePanel
import xendroid.compose.core.HudEdge
import xendroid.compose.core.HudLayout
import xendroid.compose.core.HudLook
import xendroid.compose.core.HudPlacement
import xendroid.compose.core.HudPlacements
import xendroid.compose.core.HudStyle
import xendroid.compose.core.KgslMemory
import xendroid.compose.core.ZeroFgHudReadout
import xendroid.compose.core.ZeroFgMode
import androidx.compose.ui.graphics.Shadow
import androidx.compose.ui.text.TextStyle
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.em
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.ui.Alignment
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.lerp
import xendroid.compose.ui.design.XdFonts
import xendroid.compose.ui.ingame.HudTone
import xendroid.compose.ui.ingame.PanelSection
import xendroid.compose.ui.ingame.performancePanelSections

private data class GpuCounter(
    val busy: Long,
    val total: Long,
)

/**
 * Reads `/sys/class/kgsl/kgsl/page_alloc` and permanently caches unavailability for the session
 * after the first read/permission error (e.g. Android 15 SELinux `EACCES`), preventing repeated
 * 1 Hz audit denials.
 */
internal class KgslMemoryReader(
    private val readText: () -> String = { File(KgslMemory.PATH).readText() },
) {
    @Volatile
    private var unavailable: Boolean = false

    val isUnavailable: Boolean
        get() = unavailable

    fun readBytes(): Long? {
        if (unavailable) return null
        val text = try {
            readText()
        } catch (e: CancellationException) {
            throw e
        } catch (_: Throwable) {
            unavailable = true
            return null
        }
        return KgslMemory.parse(text)
    }

    internal fun resetForTest() {
        unavailable = false
    }
}

internal object SessionKgslMemoryReader {
    private val delegate = KgslMemoryReader()

    fun readBytes(): Long? = delegate.readBytes()
}

private data class GpuSource(
    val directPercentFile: File? = null,
    val counterFile: File? = null,
)

private fun findGpuSource(): GpuSource? {
    return runCatching {
        val directCandidates = listOf(
            "/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage",
            "/sys/class/kgsl/kgsl-3d0/devfreq/gpu_load",
            "/sys/kernel/gpu/gpu_busy",
            "/sys/class/misc/mali0/device/utilization",
            "/sys/devices/platform/soc/mali0/utilization",
            "/sys/module/ged/parameters/gpu_loading",
        )
        for (path in directCandidates) {
            val f = File(path)
            if (f.isFile && f.canRead()) {
                return GpuSource(directPercentFile = f)
            }
        }

        val devfreq = File("/sys/class/devfreq")
        devfreq.listFiles()?.forEach { node ->
            val name = node.name.lowercase(Locale.US)
            if (name.contains("gpu") || name.contains("kgsl") || name.contains("3d") ||
                name.contains("mali") || name.contains("sgpu") || name.contains("xclipse")
            ) {
                for (leaf in listOf("load", "utilization", "cur_load")) {
                    val load = File(node, leaf)
                    if (load.isFile && load.canRead()) {
                        return GpuSource(directPercentFile = load)
                    }
                }
            }
        }

        val kgslBusy = File("/sys/class/kgsl/kgsl-3d0/gpubusy")
        if (kgslBusy.isFile) {
            return GpuSource(counterFile = kgslBusy)
        }

        null
    }.getOrNull()
}

internal fun parseDirectGpuPercent(raw: String?): Int? {
    if (raw.isNullOrBlank()) return null
    val match = Regex("(\\d+(?:\\.\\d+)?)").find(raw.trim()) ?: return null
    val value = match.groupValues[1].toFloatOrNull() ?: return null
    if (!value.isFinite() || value < 0f) return null
    return value.coerceIn(0f, 100f).roundToInt()
}

private fun readDirectGpuPercent(file: File): Int? =
    runCatching { parseDirectGpuPercent(file.readText()) }.getOrNull()

/** Reads the lowest connected physical Bluetooth/USB gamepad battery % on Android 12+ (API 31+). */
internal fun readControllerBatteryPercent(): Int? {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return null
    return runCatching {
        var lowest: Int? = null
        for (id in InputDevice.getDeviceIds()) {
            val dev = InputDevice.getDevice(id) ?: continue
            if (dev.isVirtual) continue
            val src = dev.sources
            val isPad = (src and InputDevice.SOURCE_GAMEPAD) == InputDevice.SOURCE_GAMEPAD ||
                (src and InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK
            if (!isPad) continue
            val bat = dev.batteryState
            if (!bat.isPresent || bat.status == BatteryState.STATUS_UNKNOWN) continue
            val cap = bat.capacity
            if (!cap.isFinite() || cap !in 0f..1f) continue
            val pct = (cap * 100f).roundToInt().coerceIn(0, 100)
            lowest = if (lowest == null) pct else minOf(lowest, pct)
        }
        lowest
    }.getOrNull()
}

private fun readGpuCounter(file: File): GpuCounter? {
    return runCatching {
        val values = file.readText().trim().split(Regex("\\s+"))
        if (values.size < 2) return null
        val busy = values[0].toLongOrNull() ?: return null
        val total = values[1].toLongOrNull() ?: return null
        if (busy < 0L || total <= 0L) return null
        GpuCounter(busy = busy, total = total)
    }.getOrNull()
}

private fun readRamUsage(context: Context): Pair<Long, Long> {
    val manager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
    val info = ActivityManager.MemoryInfo()
    manager.getMemoryInfo(info)
    return (info.totalMem - info.availMem) to info.totalMem
}

private fun readBatteryTemperature(context: Context): Float {
    val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    val temp = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
    return temp / 10.0f
}

/** The battery as the power line needs it: the sticky broadcast plus the fuel gauge's current
 *  and charge counter (Long.MIN_VALUE where the device does not report them). */
private class BatterySample(
    val percent: Int?,
    val pluggedIn: Boolean,
    val voltageRaw: Int,
    val currentRaw: Long,
    val chargeRaw: Long,
    val minutesToFull: Int?,
)

private fun readBatterySample(context: Context): BatterySample? {
    val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)) ?: return null
    val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
    val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
    val manager = context.getSystemService(BatteryManager::class.java)
    return BatterySample(
        percent = if (level >= 0 && scale > 0) level * 100 / scale else null,
        pluggedIn = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0,
        voltageRaw = intent.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0),
        currentRaw = manager?.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW) ?: Long.MIN_VALUE,
        chargeRaw = manager?.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER) ?: Long.MIN_VALUE,
        minutesToFull = manager?.computeChargeTimeRemaining()?.takeIf { it >= 0 }?.let { (it / 60_000).toInt() },
    )
}

private fun readCpuSocTemperature(): Float? {
    return runCatching {
        val thermalDir = File("/sys/class/thermal")
        thermalDir.listFiles()?.forEach { zone ->
            if (zone.name.startsWith("thermal_zone")) {
                val typeFile = File(zone, "type")
                val tempFile = File(zone, "temp")
                if (typeFile.isFile && tempFile.isFile) {
                    val type = typeFile.readText().lowercase(Locale.US)
                    if (type.contains("cpu") || type.contains("soc") || type.contains("tsens") || type.contains("mtk")) {
                        val rawTemp = tempFile.readText().trim().toFloatOrNull()
                        if (rawTemp != null && rawTemp > 0) {
                            val temp = if (rawTemp > 1000f) rawTemp / 1000f else rawTemp
                            if (temp in 10f..115f) {
                                return temp
                            }
                        }
                    }
                }
            }
        }
        null
    }.getOrNull()
}

/** 15g: the HUD's place, size and look in its preferences ([HudPlacements]' keys). */
internal class HudPreferences(private val prefs: android.content.SharedPreferences) : HudPlacements.Store {
    override fun float(key: String): Float? =
        if (prefs.contains(key)) runCatching { prefs.getFloat(key, 0f) }.getOrNull() else null
    override fun string(key: String): String? = runCatching { prefs.getString(key, null) }.getOrNull()
    override fun put(values: Map<String, Any>) {
        prefs.edit().apply {
            values.forEach { (key, value) ->
                when (value) {
                    is Float -> putFloat(key, value)
                    is String -> putString(key, value)
                }
            }
        }.apply()
    }

    companion object {
        fun of(context: Context) = HudPreferences(context.getSharedPreferences("fps_overlay", Context.MODE_PRIVATE))
    }
}

/** The battery as the power row shows it ([BatteryReadout]). */
internal data class PowerReading(val watts: Double?, val percent: Int?, val pluggedIn: Boolean, val minutesLeft: Int?, val minutesToFull: Int?)

/** One sample of what the HUD shows; null where the phone does not report it (the row is left out). */
internal data class HudSample(
    val fps: Double = 0.0,
    val frameMs: Double = 0.0,
    val submissionsPerSecond: Double? = null,
    val cpu: Float = 0f,
    val gpu: Int? = null,
    val ramUsed: Long = 0L,
    val ramTotal: Long = 0L,
    val batteryCelsius: Float = 0f,
    val socCelsius: Float? = null,
    val power: PowerReading? = null,
    val gpuMemory: Long? = null,
    val controllerBattery: Int? = null,
    /** With frame generation on: the frames per second reaching the screen (the game's and the generated ones). */
    val fgFps: Double? = null,
    val zeroFg: ZeroFgHudReadout? = null,
)

/** The rows that need the battery's readings. */
private val POWER_METRICS = setOf(HudMetric.POWER, HudMetric.BATTERY_LEVEL, HudMetric.BATTERY_TIME)

/** A row of the HUD: what is measured and its value; [tone] colours the value. */
private data class HudLine(val label: String, val value: AnnotatedString, val tone: HudTone = HudTone.NORMAL,
                           val metric: HudMetric? = null, val wrapValue: Boolean = false)

private val HudText = Color.White.copy(alpha = 0.92f)
private val HudLabel = Color.White.copy(alpha = 0.62f)
private val HudGood = Color(0xFF9BE37F)
private val HudWarn = Color(0xFFF3CF55)
private val HudBad = Color(0xFFFF8B84)

private fun toneColor(tone: HudTone): Color = when (tone) {
    HudTone.NORMAL -> HudText
    HudTone.GOOD -> HudGood
    HudTone.WARN -> HudWarn
    HudTone.BAD -> HudBad
}

/** Numbers as the phone's language writes them ("16,0" in Portuguese). */
private fun fmt(pattern: String, vararg args: Any): String = String.format(Locale.getDefault(), pattern, *args)

/**
 * [titleId]: the running game, whose own HUD place and size are used and kept (15g); [look]: box,
 * outline or plain text. [detail] (15n): FPS only, the [metrics] chosen in the menu, or the
 * performance panel, which shows every metric and then [panel]. Redesign: rows of a label and its
 * value in the app's mono font, the frame rate in green and heat near or past the limit in yellow
 * or red; a metric the phone does not report is left out instead of reading "N/A".
 */
@Composable
fun FpsOverlay(
    session: EmulatorSession,
    visible: Boolean,
    detail: HudDetail = HudDetail.FULL,
    metrics: Set<HudMetric> = HudMetric.entries.toSet(),
    modifier: Modifier = Modifier,
    pollHz: Int = 4,
    baseFontSizeSp: Float = 10f,
    titleId: String? = null,
    look: HudLook = HudLook.BOX,
    panel: PerformancePanel.Snapshot? = null,
    /** Round 2: vertical box or horizontal bar, opacity, colours, the FPS graph (every game). */
    style: HudStyle = HudStyle(),
    /** Round 2: this game's HUD size as the menu set it (null: the pinch's own). */
    scaleOverride: Float? = null,
) {
    if (!visible) return
    val compact = detail == HudDetail.COMPACT
    @Suppress("NAME_SHADOWING")
    val metrics = if (detail == HudDetail.PANEL) HudMetric.entries.toSet() else metrics
    val panelSections = if (detail == HudDetail.PANEL) panel?.let { performancePanelSections(it) } else null

    val context = LocalContext.current
    val store = remember { HudPreferences.of(context) }
    val placed = remember(titleId) { HudPlacements.read(store, titleId) }

    var offset by remember(titleId) { mutableStateOf(Offset(placed.x, placed.y)) }
    var scale by remember(titleId) { mutableStateOf(placed.scale) }
    LaunchedEffect(scaleOverride) { scaleOverride?.let { scale = it } }
    // Round 2: the last samples of the frame rate (15 s at 4 Hz), for the graph.
    var history by remember { mutableStateOf(emptyList<Float>()) }
    val keepHistory by rememberUpdatedState(style.graph)
    val currentLook by rememberUpdatedState(look)

    var containerSize by remember { mutableStateOf(IntSize.Zero) }
    val currentContainerSize by rememberUpdatedState(containerSize)

    var fps by remember { mutableStateOf(0.0) }
    var frameMs by remember { mutableStateOf(0.0) }
    var presentSubmissionsPerSecond by remember { mutableStateOf<Double?>(null) }
    var cpu by remember { mutableStateOf(0f) }
    var gpu by remember { mutableStateOf<Int?>(null) }
    var ramUsed by remember { mutableStateOf(0L) }
    var ramTotal by remember { mutableStateOf(0L) }
    var batTemp by remember { mutableStateOf(0f) }
    var socTemp by remember { mutableStateOf<Float?>(null) }
    var power by remember { mutableStateOf<PowerReading?>(null) }
    var gpuMemory by remember { mutableStateOf<Long?>(null) }
    var controllerBattery by remember { mutableStateOf<Int?>(null) }
    var fgFps by remember { mutableStateOf<Double?>(null) }
    var zeroFg by remember { mutableStateOf<ZeroFgHudReadout?>(null) }
    val batteryEstimate = remember { BatteryTimeEstimate() }

    LaunchedEffect(pollHz, compact, metrics) {
        val periodMs = 1000L / pollHz.coerceIn(1, 10)
        val cpuCount = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)

        var previousCpuMs = Process.getElapsedCpuTime()
        var previousWallNs = SystemClock.elapsedRealtimeNanos()
        var previousPresentCount = session.hostPresentSubmissionCount()
        var previousPresentNs = previousWallNs
        var previousGpu: GpuCounter? = null
        var gpuSource: GpuSource? = null
        var gpuSourceProbed = false
        var tick = 0L
        var previousGenerated = -1L
        var previousGeneratedNs = 0L

        while (true) {
            val currentFps = session.averageFps()
            val currentFrameMs = session.lastFrameTimeMs()

            if (keepHistory) history = (history + currentFps.toFloat()).takeLast(HISTORY)
            // Frame generation, once a second: the game's frames plus the generated ones, what the
            // arrow after the FPS shows; null while it is off or warming up.
            val generatedNs = SystemClock.elapsedRealtimeNanos()
            if (generatedNs - previousGeneratedNs >= 1_000_000_000L) {
                val state = runCatching { session.presentationState() }.getOrNull()
                val active = state != null && state.requested && state.state == 2
                val zeroFgOutputActive = session.zeroFgMainSurfaceActive()
                val zeroFgSample = ZeroFgHudReadout(session.zeroFgMode(), zeroFgOutputActive,
                    if (zeroFgOutputActive) session.outputFps() else null)
                zeroFg = zeroFgSample
                fgFps = if (zeroFgOutputActive) zeroFgSample.measuredOutputFps
                    else if (active && previousGenerated >= 0 && state!!.generated >= previousGenerated)
                        currentFps + (state.generated - previousGenerated) * 1e9 / (generatedNs - previousGeneratedNs) else null
                previousGenerated = if (active) state!!.generated else -1L
                previousGeneratedNs = generatedNs
            }
            if (compact) {
                fps = currentFps
                frameMs = currentFrameMs
                delay(periodMs)
                continue
            }

            if (HudMetric.HOST_SUBMISSIONS in metrics) {
                val presentCount = session.hostPresentSubmissionCount()
                val presentNs = SystemClock.elapsedRealtimeNanos()
                presentSubmissionsPerSecond = presentSubmissionRate(
                    previousPresentCount, presentCount, presentNs - previousPresentNs,
                )
                previousPresentCount = presentCount
                previousPresentNs = presentNs
            }

            var nextPower = power
            var nextGpuMemory = gpuMemory
            var nextControllerBattery = controllerBattery
            val stats = withContext(Dispatchers.IO) {
                if (HudMetric.GPU in metrics && !gpuSourceProbed) {
                    gpuSource = findGpuSource()
                    gpuSourceProbed = true
                }

                val newCpuMs = if (HudMetric.CPU in metrics) Process.getElapsedCpuTime() else previousCpuMs
                val newWallNs = SystemClock.elapsedRealtimeNanos()
                val cpuDeltaMs = newCpuMs - previousCpuMs
                val wallDeltaMs = (newWallNs - previousWallNs) / 1_000_000.0

                val cpuUsage = if (cpuDeltaMs >= 0L && wallDeltaMs > 0.0) {
                    (cpuDeltaMs.toDouble() / wallDeltaMs / cpuCount.toDouble() * 100.0)
                        .coerceIn(0.0, 100.0)
                        .toFloat()
                } else {
                    0f
                }

                previousCpuMs = newCpuMs
                previousWallNs = newWallNs

                var gpuUsage: Int? = null
                val source = gpuSource

                if (HudMetric.GPU in metrics && source?.directPercentFile != null) {
                    gpuUsage = readDirectGpuPercent(source.directPercentFile)
                } else if (HudMetric.GPU in metrics && source?.counterFile != null) {
                    val currentGpu = readGpuCounter(source.counterFile)
                    if (previousGpu != null && currentGpu != null) {
                        val busyDelta = currentGpu.busy - previousGpu!!.busy
                        val totalDelta = currentGpu.total - previousGpu!!.total
                        if (busyDelta >= 0L && totalDelta > 0L) {
                            gpuUsage = (busyDelta.toDouble() / totalDelta.toDouble() * 100.0)
                                .coerceIn(0.0, 100.0)
                                .roundToInt()
                        }
                    }
                    previousGpu = currentGpu
                }

                val bTemp = if (HudMetric.BATTERY_TEMPERATURE in metrics) readBatteryTemperature(context) else 0f
                val sTemp = if (HudMetric.SOC_TEMPERATURE in metrics) readCpuSocTemperature() else null
                val ram = if (HudMetric.RAM in metrics) readRamUsage(context) else (0L to 0L)
                // The fuel gauge once a second: four binder calls are not worth 4 Hz.
                if (metrics.any { it in POWER_METRICS } && tick % pollHz.coerceIn(1, 10) == 0L) {
                    val battery = runCatching { readBatterySample(context) }.getOrNull()
                    nextPower = battery?.let {
                        val left = batteryEstimate.sample(SystemClock.elapsedRealtime(), it.percent, it.chargeRaw,
                            it.currentRaw, it.pluggedIn)
                        PowerReading(BatteryReadout.watts(it.currentRaw, it.voltageRaw), it.percent, it.pluggedIn, left, it.minutesToFull)
                    }
                }
                // 15g: KGSL's total once a second (cached unavailable on first SELinux/IO denial).
                if (HudMetric.GPU_MEMORY in metrics && tick % pollHz.coerceIn(1, 10) == 0L) {
                    nextGpuMemory = SessionKgslMemoryReader.readBytes()
                }
                if (HudMetric.CONTROLLER_BATTERY in metrics && tick % pollHz.coerceIn(1, 10) == 0L) {
                    nextControllerBattery = readControllerBatteryPercent()
                }
                tick++
                Triple(cpuUsage, gpuUsage, ram) to (bTemp to sTemp)
            }

            fps = currentFps
            frameMs = currentFrameMs
            cpu = stats.first.first
            gpu = stats.first.second // an unreadable counter leaves the row out, never a stale percent
            ramUsed = stats.first.third.first
            ramTotal = stats.first.third.second
            batTemp = stats.second.first
            socTemp = stats.second.second
            power = nextPower
            gpuMemory = nextGpuMemory
            controllerBattery = nextControllerBattery

            delay(periodMs)
        }
    }

    val sample = HudSample(fps, frameMs, presentSubmissionsPerSecond, cpu, gpu, ramUsed, ramTotal, batTemp, socTemp, power, gpuMemory, controllerBattery, fgFps, zeroFg)
    val graph = if (style.graph) history else null
    if (style.layout == HudLayout.HORIZONTAL) {
        // Round 2: a bar along the top or the bottom; a pinch sizes it, kept for this game.
        Box(modifier.fillMaxSize()) {
            HudBar(sample, detail, metrics, look, style, scale, baseFontSizeSp, graph, panelSections,
                Modifier.align(if (style.edge == HudEdge.TOP) Alignment.TopCenter else Alignment.BottomCenter)
                    .pointerInput(titleId) {
                        detectTransformGestures { _, _, zoom, _ ->
                            scale = (scale * zoom).coerceIn(HudPlacements.MIN_SCALE, HudPlacements.MAX_SCALE)
                            HudPlacements.write(store, titleId, HudPlacement(offset.x, offset.y, scale, currentLook))
                        }
                    })
        }
        return
    }
    Box(
        modifier = modifier
            .fillMaxSize()
            .onSizeChanged { containerSize = it }
    ) {
        HudView(
            sample, detail, metrics, look, scale, baseFontSizeSp, panelSections, style, graph,
            Modifier
                .offset { IntOffset(offset.x.roundToInt(), offset.y.roundToInt()) }
                .pointerInput(titleId) {
                    detectTransformGestures { _, pan, zoom, _ ->
                        scale = (scale * zoom).coerceIn(HudPlacements.MIN_SCALE, HudPlacements.MAX_SCALE)

                        val bounds = currentContainerSize
                        val maxX = maxOf(0f, bounds.width.toFloat() - size.width)
                        val maxY = maxOf(0f, bounds.height.toFloat() - size.height)

                        offset = Offset(
                            x = (offset.x + pan.x).coerceIn(0f, maxX),
                            y = (offset.y + pan.y).coerceIn(0f, maxY)
                        )

                        // 15g: kept for this game, and as where the next game without its own starts.
                        HudPlacements.write(store, titleId, HudPlacement(offset.x, offset.y, scale, currentLook))
                    }
                },
        )
    }
}

/** The HUD's lines from one [sample]: a label, its value and how it reads; [metric] picks the label's colour. */
@Composable
private fun hudLines(sample: HudSample, metrics: Set<HudMetric>): List<HudLine> {
    val perSecond = stringResource(R.string.xd_hud_per_second)
    val charging = stringResource(R.string.xd_hud_charging)
    val fullIn = stringResource(R.string.xd_hud_full_in)
    return buildList {
        add(HudLine("FPS", buildAnnotatedString {
            withStyle(SpanStyle(fontWeight = FontWeight.Bold)) { append(fmt("%.0f", sample.fps)) }
            sample.fgFps?.let { shown ->
                withStyle(SpanStyle(color = HudLabel)) { append(" → ") }
                withStyle(SpanStyle(fontWeight = FontWeight.Bold)) { append(fmt("%.0f", shown)) }
            }
            withStyle(SpanStyle(color = HudLabel)) { append(" · ") }
            append(fmt("%.1f ms", sample.frameMs))
        }, HudTone.GOOD, null))
        sample.zeroFg?.takeIf { it.visible }?.let { zeroFg ->
            val requested = stringResource(when (zeroFg.requested) {
                ZeroFgMode.OFF -> R.string.menu_off
                ZeroFgMode.REALLY_ZERO -> R.string.menu_zerofg_reallyzero
                ZeroFgMode.ZERO -> R.string.menu_zerofg_zero
            })
            val status = stringResource(if (zeroFg.outputActive) R.string.hud_zerofg_output_active
                else R.string.hud_zerofg_waiting)
            val rate = zeroFg.measuredOutputFps?.let {
                stringResource(R.string.hud_zerofg_output_rate, fmt("%.0f", it))
            }
            add(HudLine("ZeroFG", AnnotatedString(listOfNotNull(
                stringResource(R.string.hud_zerofg_requested, requested), status, rate,
            ).joinToString(" · ")), wrapValue = true))
        }
        if (HudMetric.HOST_SUBMISSIONS in metrics) sample.submissionsPerSecond?.let {
            add(HudLine(stringResource(R.string.xd_hud_vulkan), AnnotatedString(perSecond.format(fmt("%.0f", it))), metric = HudMetric.HOST_SUBMISSIONS))
        }
        if (HudMetric.CPU in metrics) add(HudLine("CPU", AnnotatedString(fmt("%.0f%%", sample.cpu)), metric = HudMetric.CPU))
        if (HudMetric.GPU in metrics) sample.gpu?.let { add(HudLine("GPU", AnnotatedString(fmt("%d%%", it)), metric = HudMetric.GPU)) }
        if (HudMetric.GPU_MEMORY in metrics) sample.gpuMemory?.let { bytes ->
            add(HudLine(stringResource(R.string.xd_hud_gpu_memory), AnnotatedString(
                if (bytes >= 1L shl 30) fmt("%.2f GB", bytes / 1_073_741_824.0) else fmt("%.0f MB", bytes / 1_048_576.0)), metric = HudMetric.GPU_MEMORY))
        }
        if (HudMetric.RAM in metrics && sample.ramTotal > 0) {
            add(HudLine("RAM", AnnotatedString(fmt("%.1f / %.1f GB", sample.ramUsed / 1_073_741_824.0, sample.ramTotal / 1_073_741_824.0)),
                metric = HudMetric.RAM))
        }
        if (HudMetric.BATTERY_TEMPERATURE in metrics && sample.batteryCelsius > 0f) {
            val t = sample.batteryCelsius
            add(HudLine(stringResource(R.string.xd_hud_battery), AnnotatedString(fmt("%.1f °C", t)),
                when { t >= 45f -> HudTone.BAD; t >= 40f -> HudTone.WARN; else -> HudTone.NORMAL }, HudMetric.BATTERY_TEMPERATURE))
        }
        if (HudMetric.SOC_TEMPERATURE in metrics) sample.socCelsius?.let { t ->
            add(HudLine("SoC", AnnotatedString(fmt("%.0f °C", t)),
                when { t >= 95f -> HudTone.BAD; t >= 80f -> HudTone.WARN; else -> HudTone.NORMAL }, HudMetric.SOC_TEMPERATURE))
        }
        sample.power?.let { p ->
            if (HudMetric.POWER in metrics) (if (p.pluggedIn) charging else p.watts?.let { fmt("%.1f W", it) })?.let {
                add(HudLine(stringResource(R.string.xd_hud_power), AnnotatedString(it), metric = HudMetric.POWER))
            }
            if (HudMetric.BATTERY_LEVEL in metrics) p.percent?.let { level ->
                add(HudLine(stringResource(R.string.xd_hud_charge), AnnotatedString("$level%"), when {
                    p.pluggedIn -> HudTone.NORMAL; level <= 15 -> HudTone.BAD; level <= 25 -> HudTone.WARN; else -> HudTone.NORMAL
                }, HudMetric.BATTERY_LEVEL))
            }
            if (HudMetric.BATTERY_TIME in metrics) (if (p.pluggedIn) p.minutesToFull?.let { fullIn.format(BatteryReadout.duration(it)) }
                else p.minutesLeft?.let { "~" + BatteryReadout.duration(it) })?.let {
                add(HudLine(stringResource(R.string.xd_hud_battery_time), AnnotatedString(it), metric = HudMetric.BATTERY_TIME))
            }
        }
        if (HudMetric.CONTROLLER_BATTERY in metrics) sample.controllerBattery?.let { level ->
            add(HudLine(stringResource(R.string.xd_hud_controller_battery), AnnotatedString("$level%"), when {
                level <= 10 -> HudTone.BAD
                level <= 20 -> HudTone.WARN
                else -> HudTone.NORMAL
            }, HudMetric.CONTROLLER_BATTERY))
        }
    }
}

/** Round 2: each metric's colour on the HUD (labels, and the graph for the frame rate). */
private fun metricColor(metric: HudMetric?): Color = when (metric) {
    null -> HudGood
    HudMetric.CPU -> Color(0xFF7FB8FF)
    HudMetric.GPU -> Color(0xFFFFB36B)
    HudMetric.GPU_MEMORY -> Color(0xFFFF9BD0)
    HudMetric.RAM -> Color(0xFFC79BFF)
    HudMetric.BATTERY_TEMPERATURE, HudMetric.SOC_TEMPERATURE -> Color(0xFF6EE7D8)
    HudMetric.POWER -> Color(0xFFF3CF55)
    HudMetric.BATTERY_LEVEL -> Color(0xFF9BE37F)
    HudMetric.BATTERY_TIME -> Color(0xFFFFD58A)
    HudMetric.HOST_SUBMISSIONS -> Color(0xFFB8C4BD)
    HudMetric.CONTROLLER_BATTERY -> Color(0xFF7FE3B2)
}

/** The label's colour: grey at no colour, the metric's own at full ([HudStyle.colors]). */
private fun labelColor(line: HudLine, colors: Float): Color = lerp(HudLabel, metricColor(line.metric), colors)

/** The value's colour: a warning or the frame rate keep theirs, faded toward white as the colours go. */
private fun valueColor(line: HudLine, colors: Float): Color =
    if (line.tone == HudTone.WARN || line.tone == HudTone.BAD) toneColor(line.tone) else lerp(HudText, toneColor(line.tone), colors)

private fun hudTextStyle(look: HudLook, baseFontSizeSp: Float, scale: Float) = TextStyle(
    fontFamily = XdFonts.mono,
    fontWeight = FontWeight.SemiBold,
    fontSize = (baseFontSizeSp * scale).sp,
    lineHeight = (baseFontSizeSp * scale * 1.4f).sp,
    fontFeatureSettings = "tnum",
    // 15g: an outline (a dark halo around the letters) instead of the box, or plain text.
    shadow = if (look == HudLook.OUTLINE) Shadow(Color.Black, Offset(1f, 1f), blurRadius = 4f) else null,
)

private fun Modifier.hudBackground(look: HudLook, style: HudStyle, scale: Float): Modifier =
    if (look == HudLook.BOX && style.opacity > 0f) background(Color.Black.copy(alpha = style.opacity), RoundedCornerShape((8 * scale).dp)) else this

/**
 * The HUD as drawn, from one [sample]: FPS alone (compact), the chosen [metrics] as rows of a
 * label and its value, or (the panel, [panelSections]) every metric under "Now" and then the
 * panel's groups. [look]: box, outline or plain text; [scale]: the player's pinch; [style]: the
 * background's opacity and how coloured the labels are; [graph]: the frame rate's last seconds.
 */
@Composable
internal fun HudView(
    sample: HudSample,
    detail: HudDetail,
    metrics: Set<HudMetric>,
    look: HudLook,
    scale: Float = 1f,
    baseFontSizeSp: Float = 10f,
    panelSections: List<PanelSection>? = null,
    style: HudStyle = HudStyle(),
    graph: List<Float>? = null,
    modifier: Modifier = Modifier,
) {
    val compact = detail == HudDetail.COMPACT
    val rows = if (compact) emptyList() else hudLines(sample, metrics)
    val text = hudTextStyle(look, baseFontSizeSp, scale)
    Column(
        modifier
            .hudBackground(look, style, scale)
            .padding(horizontal = (8 * scale).dp, vertical = (5 * scale).dp)
            // The rows as wide as the widest, values to the right; the panel wraps its longer lines.
            .widthIn(max = (if (panelSections != null) 300 else 260).times(scale).dp)
            .width(IntrinsicSize.Max),
    ) {
        if (compact) {
            Text(buildAnnotatedString {
                withStyle(SpanStyle(color = lerp(HudText, HudGood, style.colors))) { append(fmt("%.0f", sample.fps)) }
                sample.fgFps?.let { shown ->
                    withStyle(SpanStyle(color = HudLabel)) { append(" → ") }
                    withStyle(SpanStyle(color = lerp(HudText, HudGood, style.colors))) { append(fmt("%.0f", shown)) }
                }
                append(" FPS")
                withStyle(SpanStyle(color = HudLabel)) { append(" · ") }
                append(fmt("%.1f ms", sample.frameMs))
            }, style = text, color = HudText, maxLines = 1)
            graph?.let { FpsGraph(it, style.colors, Modifier.padding(top = (3 * scale).dp).width((96 * scale).dp).height((18 * scale).dp)) }
        } else {
            if (panelSections != null) HudHeading(stringResource(R.string.xd_hud_now), text)
            rows.forEachIndexed { i, line ->
                HudRow(line, text, scale, style.colors)
                if (i == 0) graph?.let { FpsGraph(it, style.colors, Modifier.fillMaxWidth().padding(vertical = (2 * scale).dp).height((18 * scale).dp)) }
            }
            panelSections?.forEach { section ->
                Box(Modifier.fillMaxWidth().padding(vertical = (4 * scale).dp).height(1.dp).background(Color.White.copy(alpha = 0.12f)))
                HudHeading(section.title, text)
                section.lines.forEach { line -> Text(line.text, style = text, color = toneColor(line.tone)) }
            }
        }
    }
}

/**
 * Round 2: the HUD as a bar along an edge, GameHub-style: each metric's label in its colour and the
 * value beside it, in one line, with the frame rate's graph after the FPS. The panel's groups, when
 * on, hang below the bar (above it at the bottom edge).
 */
@Composable
internal fun HudBar(
    sample: HudSample,
    detail: HudDetail,
    metrics: Set<HudMetric>,
    look: HudLook,
    style: HudStyle,
    scale: Float = 1f,
    baseFontSizeSp: Float = 10f,
    graph: List<Float>? = null,
    panelSections: List<PanelSection>? = null,
    modifier: Modifier = Modifier,
) {
    val text = hudTextStyle(look, baseFontSizeSp, scale)
    val lines = if (detail == HudDetail.COMPACT) hudLines(sample, emptySet()).take(1) else hudLines(sample, metrics)
    val bar: @Composable () -> Unit = {
        Row(
            Modifier.padding(top = if (style.edge == HudEdge.TOP) (4 * scale).dp else 0.dp, bottom = if (style.edge == HudEdge.BOTTOM) (4 * scale).dp else 0.dp)
                .hudBackground(look, style, scale)
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = (10 * scale).dp, vertical = (4 * scale).dp),
            horizontalArrangement = Arrangement.spacedBy((12 * scale).dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            lines.forEachIndexed { i, line ->
                Row(horizontalArrangement = Arrangement.spacedBy((5 * scale).dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(line.label, style = text.copy(fontWeight = FontWeight.Bold), color = labelColor(line, style.colors), maxLines = 1)
                    Text(line.value, style = text, color = valueColor(line, style.colors), maxLines = 1)
                }
                if (i == 0) graph?.let { FpsGraph(it, style.colors, Modifier.width((64 * scale).dp).height((14 * scale).dp)) }
            }
        }
    }
    Column(modifier, horizontalAlignment = Alignment.CenterHorizontally) {
        if (style.edge == HudEdge.TOP) bar()
        panelSections?.let { sections ->
            Column(Modifier.padding(vertical = (4 * scale).dp).hudBackground(look, style, scale)
                .padding(horizontal = (8 * scale).dp, vertical = (5 * scale).dp).widthIn(max = (300 * scale).dp)) {
                sections.forEachIndexed { i, section ->
                    if (i > 0) Box(Modifier.fillMaxWidth().padding(vertical = (4 * scale).dp).height(1.dp).background(Color.White.copy(alpha = 0.12f)))
                    HudHeading(section.title, text)
                    section.lines.forEach { line -> Text(line.text, style = text, color = toneColor(line.tone)) }
                }
            }
        }
        if (style.edge == HudEdge.BOTTOM) bar()
    }
}

/** The frame rate's last seconds as a line, scaled to 60 FPS (or the highest seen); a 30 FPS guide. */
@Composable
private fun FpsGraph(samples: List<Float>, colors: Float, modifier: Modifier) {
    val line = lerp(HudText, HudGood, colors)
    Canvas(modifier) {
        if (samples.size < 2) return@Canvas
        val top = maxOf(60f, samples.max())
        val guide = size.height * (1f - 30f / top)
        drawLine(Color.White.copy(alpha = 0.16f), Offset(0f, guide), Offset(size.width, guide), strokeWidth = 1f)
        val step = size.width / (HISTORY - 1)
        val start = size.width - step * (samples.size - 1)
        val path = Path()
        samples.forEachIndexed { i, fps ->
            val x = start + step * i
            val y = size.height * (1f - (fps / top).coerceIn(0f, 1f))
            if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
        }
        drawPath(path, line, style = Stroke(width = 1.5.dp.toPx()))
    }
}

@Composable
private fun HudRow(line: HudLine, style: TextStyle, scale: Float, colors: Float) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(line.label, style = style, color = labelColor(line, colors), maxLines = 1)
        Text(line.value, style = style, color = valueColor(line, colors),
            maxLines = if (line.wrapValue) Int.MAX_VALUE else 1,
            textAlign = if (line.wrapValue) TextAlign.End else null,
            modifier = (if (line.wrapValue) Modifier.weight(1f) else Modifier).padding(start = (14 * scale).dp))
    }
}

@Composable
private fun HudHeading(text: String, style: TextStyle) {
    Text(text.uppercase(), style = style.copy(fontFamily = XdFonts.body, fontWeight = FontWeight.Bold, fontSize = style.fontSize * 0.82f,
        letterSpacing = 0.12.em), color = HudLabel, modifier = Modifier.padding(bottom = 2.dp))
}

/** How many frame rate samples the graph keeps: 15 s at the HUD's 4 Hz. */
private const val HISTORY = 60
