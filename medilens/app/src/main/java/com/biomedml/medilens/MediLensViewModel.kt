package com.biomedml.medilens

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.util.LruCache
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.biomedml.medilens.data.Category
import com.biomedml.medilens.data.Check
import com.biomedml.medilens.data.HistoryStore
import com.biomedml.medilens.data.Outcome
import com.biomedml.medilens.data.Prefs
import com.biomedml.medilens.ml.Framing
import com.biomedml.medilens.ml.GEOMETRY
import com.biomedml.medilens.ml.ImageLoader
import com.biomedml.medilens.ml.ModelResult
import com.biomedml.medilens.ml.ModelStore
import com.biomedml.medilens.ml.Preprocess
import com.biomedml.medilens.ml.RgbImage
import com.biomedml.medilens.ml.Task
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.receiveAsFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.util.UUID
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** A photo opened for checking, decoded the way the training images were. */
class Photo(
    val bytes: ByteArray,
    /** Decoded at the size Pillow's draft mode would have used for the training images. */
    val image: RgbImage,
    /** For the screen, at most 2048 px. */
    val preview: Bitmap,
    /** How far the person may zoom in, so the framed area keeps enough real pixels. */
    val maxZoom: Float,
)

/** Where the current check is. */
sealed interface Stage {
    data object Idle : Stage
    data object Opening : Stage
    class Framing(val photo: Photo) : Stage

    /** [step]: 0 preparing the image, 1 recognising its type, 2 looking for signs, 3 done. */
    class Analyzing(val step: Int, val image: ImageBitmap?, val skipsSigns: Boolean = false) : Stage
    class Failed(val message: String) : Stage
}

sealed interface NavEvent {
    data object ToFrame : NavEvent
    data class ToResult(val id: String) : NavEvent
}

@OptIn(ExperimentalCoroutinesApi::class)
class MediLensViewModel(app: Application) : AndroidViewModel(app) {
    val prefs = Prefs(app)
    private val history = HistoryStore(app.filesDir)
    private val store = ModelStore(app)

    // All model work runs on one background thread (ModelStore isn't thread-safe), and
    // all history file work on another, so neither waits for the other.
    private val worker = Dispatchers.Default.limitedParallelism(1)
    private val io = Dispatchers.IO.limitedParallelism(1)

    private val _checks = MutableStateFlow<List<Check>>(emptyList())

    /** Saved checks, newest first. */
    val checks: StateFlow<List<Check>> = _checks.asStateFlow()

    private val _historyLoaded = MutableStateFlow(false)
    val historyLoaded: StateFlow<Boolean> = _historyLoaded.asStateFlow()

    /** Checks made while "Save checks" is off: shown, never written to storage. */
    private val transient = MutableStateFlow<Map<String, Check>>(emptyMap())

    private val _stage = MutableStateFlow<Stage>(Stage.Idle)
    val stage: StateFlow<Stage> = _stage.asStateFlow()

    private val _rerunning = MutableStateFlow<String?>(null)

    /** Id of a check whose image type is being changed (its specialist runs again). */
    val rerunning: StateFlow<String?> = _rerunning.asStateFlow()

    private val _events = Channel<NavEvent>(Channel.BUFFERED)
    val events: Flow<NavEvent> = _events.receiveAsFlow()

    private val images = LruCache<String, ImageBitmap>(60)
    private val pendingDeletes = HashMap<String, Check>()

    /** The newest check's model input, so its image type can be changed without the photo. */
    private var lastInput: Pair<String, FloatArray>? = null
    private var job: Job? = null

    init {
        viewModelScope.launch {
            val loaded = withContext(io) {
                history.load().also { list ->
                    // Images whose check was deleted just before the app closed.
                    val keep = list.map { "${it.id}.jpg" }.toSet()
                    history.imageFile("x").parentFile?.listFiles()
                        ?.filter { it.name.endsWith(".jpg") && it.name !in keep }
                        ?.forEach { it.delete() }
                }
            }
            _checks.value = loaded
            _historyLoaded.value = true
        }
        // Load the models in the background (the first start also copies them out of the
        // app, about 300 MB), so the first check is quick.
        viewModelScope.launch(worker) {
            runCatching {
                store.classifier(Task.ROUTER)
                Task.SPECIALISTS.forEach { store.classifier(it) }
            }
        }
    }

    // ------------------------------------------------------------------ checking

    fun open(uri: Uri) {
        job?.cancel()
        _stage.value = Stage.Opening
        _events.trySend(NavEvent.ToFrame)
        job = viewModelScope.launch {
            try {
                val photo = withContext(Dispatchers.Default) { loadPhoto(uri) }
                _stage.value = Stage.Framing(photo)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _stage.value = Stage.Failed("MediLens couldn't open this image. Please try another photo.")
            }
        }
    }

    private fun loadPhoto(uri: Uri): Photo {
        val bytes = ImageLoader.readBytes(getApplication<Application>().contentResolver, uri)
        val loaded = ImageLoader.load(bytes, GEOMETRY.shortSide)
        val full = ImageLoader.toBitmap(loaded.image)
        val longest = max(full.width, full.height)
        val preview = if (longest > 2048) {
            val s = 2048f / longest
            Bitmap.createScaledBitmap(full, (full.width * s).roundToInt(), (full.height * s).roundToInt(), true)
                .also { full.recycle() }
        } else full
        val originalShort = min(loaded.originalWidth, loaded.originalHeight)
        return Photo(bytes, loaded.image, preview, maxZoom = (originalShort / 320f).coerceIn(1f, 6f))
    }

    /** Check the framed part of the open photo: prepare it, recognise its type, look for signs. */
    fun check(framing: Framing) {
        val photo = (_stage.value as? Stage.Framing)?.photo ?: return
        job?.cancel()
        val shown = framedPreview(photo, framing)
        _stage.value = Stage.Analyzing(0, shown)
        job = viewModelScope.launch {
            try {
                var t = System.nanoTime()
                val prepared = withContext(worker) { prepare(photo, framing) }
                val seen = ImageLoader.toBitmap(prepared.crop)
                pace(t)

                _stage.value = Stage.Analyzing(1, shown)
                t = System.nanoTime()
                val router = withContext(worker) { store.classify(Task.ROUTER, prepared.tensor) }
                pace(t)

                val top = router.top
                val task = if (top.key != "other" && top.probability >= Outcome.TYPE_SURE) Task.forRouterClass(top.key) else null
                var specialist: ModelResult? = null
                if (task != null) {
                    _stage.value = Stage.Analyzing(2, shown)
                    t = System.nanoTime()
                    specialist = withContext(worker) { store.classify(task, prepared.tensor) }
                    pace(t)
                }
                _stage.value = Stage.Analyzing(3, shown, skipsSigns = task == null)

                val check = Check(
                    id = UUID.randomUUID().toString(),
                    time = System.currentTimeMillis(),
                    router = router.scores.associate { it.key to it.probability },
                    task = task?.key,
                    scores = specialist?.scores?.associate { it.key to it.probability } ?: emptyMap(),
                )
                withContext(NonCancellable) { keep(check, seen) }
                lastInput = check.id to prepared.tensor
                delay(350) // let the last tick land before the result slides in
                _events.send(NavEvent.ToResult(check.id))
                _stage.value = Stage.Idle
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                _stage.value = Stage.Failed("Something went wrong while checking this image. Please try again.")
            }
        }
    }

    /** Each step stays on screen long enough to be read and felt, even on a fast phone. */
    private suspend fun pace(startNanos: Long) {
        val ms = (System.nanoTime() - startNanos) / 1_000_000
        if (ms < STEP_MS) delay(STEP_MS - ms)
    }

    private fun prepare(photo: Photo, framing: Framing): com.biomedml.medilens.ml.Prepared {
        val w = photo.image.width
        val h = photo.image.height
        val image = if (framing.isWhole(w, h)) {
            photo.image // exactly the training pipeline
        } else {
            val need = framing.decodeShortSide(w, h, GEOMETRY.shortSide)
            if (need > min(w, h)) {
                // Zoomed in: decode the photo larger, so the framed part keeps its detail.
                val sharper = ImageLoader.load(photo.bytes, need).image
                framing.crop(sharper, sharper.width.toFloat() / w)
            } else {
                framing.crop(photo.image, 1f)
            }
        }
        return Preprocess.run(image, GEOMETRY, ImageLoader::jpegRoundTrip)
    }

    /** What the frame showed (the model's view), cut from the screen preview. */
    private fun framedPreview(photo: Photo, framing: Framing): ImageBitmap {
        val p = photo.preview
        val s = p.width.toFloat() / photo.image.width
        val side = (framing.outerSide / Framing.OUTER_PER_FRAME * s).roundToInt().coerceIn(1, min(p.width, p.height))
        val left = (framing.centerX * s - side / 2f).roundToInt().coerceIn(0, p.width - side)
        val top = (framing.centerY * s - side / 2f).roundToInt().coerceIn(0, p.height - side)
        return Bitmap.createBitmap(p, left, top, side, side).asImageBitmap()
    }

    fun cancelCheck() {
        job?.cancel()
        _stage.value = Stage.Idle
    }

    fun closePhoto() {
        if (_stage.value !is Stage.Analyzing) cancelCheck()
    }

    /** The person says what kind of image this is: run that specialist on the same input. */
    fun chooseType(id: String, category: Category) {
        val (inputId, input) = lastInput ?: return
        if (inputId != id || _rerunning.value != null) return
        _rerunning.value = id
        viewModelScope.launch {
            try {
                val t = System.nanoTime()
                val result = withContext(worker) { store.classify(Task.of(category.key), input) }
                pace(t)
                update(id) {
                    it.copy(task = category.key, scores = result.scores.associate { s -> s.key to s.probability }, typeChosenByUser = true)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (_: Throwable) {
                // The result stays as it was.
            } finally {
                _rerunning.value = null
            }
        }
    }

    /** Whether this check can still be re-run with another image type (only the newest one). */
    fun canChangeType(id: String) = lastInput?.first == id

    // ------------------------------------------------------------------ model facts

    private val facts = HashMap<String, JSONObject>()

    private fun facts(task: String): JSONObject = facts.getOrPut(task) {
        JSONObject(getApplication<Application>().assets.open("models/$task.json").bufferedReader().use { it.readText() })
    }

    /** How often the model recognised this class on its test images (0..1). */
    fun sensitivity(task: String, key: String): Float? =
        runCatching { facts(task).optJSONObject("test_sensitivity")?.optDouble(key)?.toFloat() }.getOrNull()?.takeIf { !it.isNaN() }

    /** The model's accuracy on its test images (0..1). */
    fun testAccuracy(task: String): Float? =
        runCatching { facts(task).optDouble("test_accuracy").toFloat() }.getOrNull()?.takeIf { !it.isNaN() }

    // ------------------------------------------------------------------ history

    fun observe(id: String): Flow<Check?> = combine(_checks, transient) { list, t -> t[id] ?: list.firstOrNull { it.id == id } }

    fun find(id: String): Check? = transient.value[id] ?: _checks.value.firstOrNull { it.id == id }

    fun cachedImage(id: String): ImageBitmap? = images.get(id)

    suspend fun image(id: String): ImageBitmap? = images.get(id) ?: withContext(io) {
        val f = history.imageFile(id)
        if (f.exists()) BitmapFactory.decodeFile(f.path)?.asImageBitmap() else null
    }?.also { images.put(id, it) }

    private suspend fun keep(check: Check, seen: Bitmap) {
        images.put(check.id, seen.asImageBitmap())
        if (prefs.saveHistory.value) {
            val list = listOf(check) + _checks.value
            _checks.value = list
            withContext(io) {
                history.saveImage(check.id, seen)
                history.save(list)
            }
        } else {
            transient.value = transient.value + (check.id to check)
        }
    }

    private fun update(id: String, change: (Check) -> Check) {
        transient.value[id]?.let { transient.value = transient.value + (id to change(it)) }
        if (_checks.value.any { it.id == id }) {
            val list = _checks.value.map { if (it.id == id) change(it) else it }
            _checks.value = list
            persist(list)
        }
    }

    private fun persist(list: List<Check>) {
        viewModelScope.launch(io) { runCatching { history.save(list) } }
    }

    /** Removes a check from the list; its image goes once the "Undo" chance has passed. */
    fun delete(id: String) {
        transient.value = transient.value - id
        val check = _checks.value.firstOrNull { it.id == id } ?: return
        pendingDeletes[id] = check
        val list = _checks.value - check
        _checks.value = list
        persist(list)
    }

    fun undoDelete(id: String) {
        val check = pendingDeletes.remove(id) ?: return
        val list = (_checks.value + check).sortedByDescending { it.time }
        _checks.value = list
        persist(list)
    }

    fun finishDelete(id: String) {
        if (pendingDeletes.remove(id) == null) return
        images.remove(id)
        viewModelScope.launch(io) { history.deleteImage(id) }
    }

    fun deleteAll() {
        pendingDeletes.clear()
        _checks.value = emptyList()
        transient.value = emptyMap()
        images.evictAll()
        lastInput = null
        viewModelScope.launch(io) { history.deleteAll() }
    }

    override fun onCleared() {
        job?.cancel()
        // viewModelScope is cancelled; close the sessions on the worker itself, after any
        // model call still running there.
        CoroutineScope(worker).launch { store.close() }
        super.onCleared()
    }

    private companion object {
        const val STEP_MS = 650L
    }
}
