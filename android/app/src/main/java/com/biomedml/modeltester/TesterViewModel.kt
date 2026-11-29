package com.biomedml.modeltester

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.biomedml.modeltester.ml.Engine
import com.biomedml.modeltester.ml.ImageLoader
import com.biomedml.modeltester.ml.ModelInfo
import com.biomedml.modeltester.ml.ModelResult
import com.biomedml.modeltester.ml.ModelStore
import com.biomedml.modeltester.ml.ModelVersion
import com.biomedml.modeltester.ml.Preprocess
import com.biomedml.modeltester.ml.Task
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.ceil

/** The photo prepared for one model version. */
class PreparedInput(
    val preview: Bitmap,          // the centre crop the models see
    val tensor: FloatArray,
    val description: String,      // sizes and decoding notes, for the screen
    val prepMillis: Double,
)

/** The photo after decoding and preprocessing, once per model version (their sizes differ). */
class InputImage(val byVersion: Map<ModelVersion, PreparedInput>) {
    fun of(v: ModelVersion): PreparedInput = byVersion.getValue(v)
}

/** Router answer plus the specialist that ran (if any) and its test-set scores. */
class Analysis(
    val router: ModelResult,
    val specialist: ModelResult?,
    val specialistInfo: ModelInfo?,
    val forcedByUser: Boolean,
)

/** The same image through the v2 and the v1 models. */
class Comparison(val engine: Engine, val v2: List<ModelResult>, val v1: List<ModelResult>)

class BenchmarkRow(
    val task: Task, val version: ModelVersion, val threads: Int,
    val medianMs: Double, val p90Ms: Double, val runs: Int,
)

data class UiState(
    val version: ModelVersion = ModelVersion.V2,
    val engine: Engine = Engine.CPU,
    val specialistOverride: Task? = null, // null = follow the router
    val busy: String? = null,
    val progress: Float? = null,          // speed test progress 0..1
    val error: String? = null,
    val input: InputImage? = null,
    val analysis: Analysis? = null,
    val comparison: Comparison? = null,
    val benchmark: List<BenchmarkRow>? = null,
    val benchmarkEngine: Engine? = null,
)

@OptIn(ExperimentalCoroutinesApi::class)
class TesterViewModel(app: Application) : AndroidViewModel(app) {
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()

    // All model work runs on one background thread, one job at a time, so the
    // sessions in ModelStore are never used from two threads at once.
    private val worker = Dispatchers.Default.limitedParallelism(1)
    private val store = ModelStore(app)
    private var job: Job? = null

    /** Threads for normal runs: up to 4 (typically the phone's fast cores). */
    val runThreads: Int = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)

    fun onImageChosen(uri: Uri) = launch("Reading the image…", clearResults = true) {
        val bytes = ImageLoader.readBytes(getApplication<Application>().contentResolver, uri)
        val prepared = ModelVersion.entries.associateWith { v -> prepare(bytes, v) }
        val input = InputImage(prepared)
        publish { it.copy(input = input) }
        analyze(input)
    }

    private fun prepare(bytes: ByteArray, v: ModelVersion): PreparedInput {
        val g = v.geometry
        val loaded = ImageLoader.load(bytes, g.shortSide)
        val start = System.nanoTime()
        val prepared = Preprocess.run(loaded.image, g, ImageLoader::jpegRoundTrip)
        val prepMs = (System.nanoTime() - start) / 1e6
        val notes = buildList {
            if (loaded.rotatedByExif) add("rotated per EXIF")
            if (loaded.sampleSize > 1) add("decoded at 1/${loaded.sampleSize} size")
            if (loaded.strippedColourTags) add("colour profile ignored, as in training")
        }
        return PreparedInput(
            preview = ImageLoader.toBitmap(prepared.crop),
            tensor = prepared.tensor,
            description = "${loaded.originalWidth} × ${loaded.originalHeight} ${loaded.format}" +
                (if (notes.isEmpty()) "" else " (${notes.joinToString(", ")})") +
                " → ${prepared.resizedWidth} × ${prepared.resizedHeight} → centre ${g.crop} × ${g.crop}",
            prepMillis = prepMs,
        )
    }

    fun setVersion(v: ModelVersion) = changeSettings { it.copy(version = v) }
    fun setEngine(e: Engine) = changeSettings { it.copy(engine = e) }
    fun setSpecialistOverride(t: Task?) = changeSettings { it.copy(specialistOverride = t) }
    fun dismissError() = _state.update { it.copy(error = null) }
    fun showError(message: String) = _state.update { it.copy(error = message) }

    private fun changeSettings(change: (UiState) -> UiState) {
        if (change(_state.value) == _state.value) return // same option tapped again
        // An old comparison would describe other settings; drop it.
        _state.update { change(it).copy(comparison = null) }
        val input = _state.value.input ?: return
        launch("Running the models…") { analyze(input) }
    }

    private suspend fun analyze(input: InputImage) {
        val s = _state.value
        val tensor = input.of(s.version).tensor
        store.keepOnly(s.version, s.engine, runThreads)
        val router = store.classify(Task.ROUTER, s.version, s.engine, runThreads, tensor)
        val task = s.specialistOverride ?: Task.forRouterClass(router.top.key)
        val specialist = task?.let { store.classify(it, s.version, s.engine, runThreads, tensor) }
        val info = task?.let { store.info(it, s.version) }
        publish { it.copy(analysis = Analysis(router, specialist, info, s.specialistOverride != null)) }
    }

    /** Router + the specialist from the current analysis, with the v2 and the v1 models (warm runs). */
    fun compare() {
        val input = _state.value.input ?: return
        launch("Comparing v2 and v1…") {
            val s = _state.value
            val tasks = listOfNotNull(Task.ROUTER, s.analysis?.specialist?.task)
            fun run(v: ModelVersion) = tasks.map { store.classify(it, v, s.engine, runThreads, input.of(v).tensor) }
            val v2 = run(ModelVersion.V2)
            val v1 = run(ModelVersion.V1)
            store.keepOnly(s.version, s.engine, runThreads)
            publish { it.copy(comparison = Comparison(s.engine, v2, v1)) }
        }
    }

    /**
     * Times every model (one run, no test-time augmentation) with 1 and 4 threads on the
     * selected engine. Per configuration: warm up for at least 1 s and 3 runs, then about
     * 8 s of timed runs (at least 10, at most 50), reusing one input tensor so only the
     * model is timed. All configurations run twice, forwards then backwards, so slow-downs
     * from heat or clock changes do not always land on the same models; each row keeps the
     * faster of its two passes.
     */
    fun runBenchmark() {
        launch("Speed test…") {
            val s = _state.value
            store.closeAll()
            val configs = ModelVersion.entries.flatMap { v ->
                Task.entries.flatMap { t -> listOf(1, 4).map { th -> Triple(t, v, th) } }
            }
            val order = configs + configs.reversed()
            val best = HashMap<Triple<Task, ModelVersion, Int>, BenchmarkRow>()
            for ((i, cfg) in order.withIndex()) {
                val (task, version, th) = cfg
                publish {
                    it.copy(busy = "Speed test, pass ${if (i < configs.size) 1 else 2} of 2: ${task.title} " +
                        "${version.key}, $th thread${if (th > 1) "s" else ""}",
                        progress = i.toFloat() / order.size)
                }
                val crop = version.geometry.crop
                val input = s.input?.of(version)?.tensor ?: FloatArray(3 * crop * crop)
                val model = store.classifier(task, version, s.engine, th)
                val times = model.inputTensor(input).use { tensor ->
                    val warmStart = System.nanoTime()
                    var warm = 0
                    while (warm < 3 || System.nanoTime() - warmStart < 1_000_000_000L) {
                        model.logits(tensor)
                        warm++
                        currentCoroutineContext().ensureActive()
                    }
                    val perRunMs = (System.nanoTime() - warmStart) / 1e6 / warm
                    val runs = ceil(8000.0 / perRunMs).toInt().coerceIn(10, 50)
                    val ms = ArrayList<Double>(runs)
                    repeat(runs) {
                        currentCoroutineContext().ensureActive()
                        val t0 = System.nanoTime()
                        model.logits(tensor)
                        ms += (System.nanoTime() - t0) / 1e6
                    }
                    ms.sorted()
                }
                val row = BenchmarkRow(task, version, th, median(times), percentile90(times), times.size)
                val prev = best[cfg]
                if (prev == null || row.medianMs < prev.medianMs) best[cfg] = row
                store.closeAll() // one model in memory at a time
            }
            publish { st -> st.copy(benchmark = configs.map { best.getValue(it) }, benchmarkEngine = s.engine) }
        }
    }

    private fun median(sorted: List<Double>): Double {
        val n = sorted.size
        return if (n % 2 == 1) sorted[n / 2] else (sorted[n / 2 - 1] + sorted[n / 2]) / 2
    }

    /** Nearest-rank 90th percentile. */
    private fun percentile90(sorted: List<Double>): Double =
        sorted[(ceil(0.9 * sorted.size).toInt() - 1).coerceIn(0, sorted.size - 1)]

    /**
     * Runs [block] on the worker, replacing any earlier job. A model call cannot be
     * interrupted, so a replaced job may still finish its current call; [publish]
     * makes sure such a stale job never writes to the screen.
     */
    private fun launch(message: String, clearResults: Boolean = false, block: suspend () -> Unit) {
        job?.cancel()
        _state.update {
            if (clearResults) it.copy(busy = message, progress = null, error = null, input = null,
                analysis = null, comparison = null)
            else it.copy(busy = message, progress = null, error = null)
        }
        job = viewModelScope.launch {
            val me = coroutineContext[Job]
            try {
                withContext(worker) { block() }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                if (job === me) _state.update { it.copy(error = "${e.javaClass.simpleName}: ${e.message}") }
            } finally {
                if (job === me) _state.update { it.copy(busy = null, progress = null) }
            }
        }
    }

    /**
     * Update the screen only if the calling job is still the current one. The check
     * and the update run on the main thread, where launch() cancels jobs, so a job
     * cancelled in between cannot slip its update in.
     */
    private suspend fun publish(change: (UiState) -> UiState) = withContext(Dispatchers.Main.immediate) {
        ensureActive()
        _state.update(change)
    }

    override fun onCleared() {
        job?.cancel()
        // viewModelScope is already cancelled here. Close the sessions on the worker
        // itself, so a model call still in progress finishes before its session closes.
        CoroutineScope(worker).launch { store.closeAll() }
        super.onCleared()
    }
}
