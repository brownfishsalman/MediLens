package com.biomedml.modeltester.ml

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.File

/**
 * One model file's settings and test-set scores, from its .json next to the .onnx:
 * class names, test-time augmentation and calibration temperature (v2; chosen on
 * validation images), and the test accuracy / per-class sensitivity.
 */
class ModelInfo(
    val task: Task,
    val version: ModelVersion,
    val classes: List<String>,
    val names: List<String>,
    val tta: String,
    val temperature: Float,
    val architecture: String?,
    val testAccuracy: Float?,
    val testSensitivity: Map<String, Float>,
)

/**
 * Loads models from the app's assets (assets/models/<task>_<version>.onnx, copied
 * from models/final and models/final_v1 at build time) and keeps their sessions.
 * The first use of a model copies it from the APK to the app's private storage, so
 * ONNX Runtime reads it from a file (a v2 model is about 110 MB; reading it into a
 * Java byte array first would double the memory needed).
 * Not thread-safe: the view model calls it from one worker at a time.
 */
class ModelStore(private val context: Context) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment().also {
        // Belt and braces: the telemetry provider and network permissions are also
        // removed in AndroidManifest.xml.
        try {
            it.setTelemetry(false)
        } catch (e: Exception) {
            Log.w("ModelStore", "could not switch ONNX Runtime telemetry off", e)
        }
    }
    private val sessions = HashMap<String, OnnxClassifier>()
    private val infos = HashMap<String, ModelInfo>()

    private fun name(task: Task, version: ModelVersion) = "${task.key}_${version.key}"

    fun info(task: Task, version: ModelVersion): ModelInfo = infos.getOrPut(name(task, version)) {
        val json = JSONObject(readText("models/${name(task, version)}.json"))
        val classes = json.getJSONArray("classes").let { a -> List(a.length()) { a.getString(it) } }
        val names = json.optJSONArray("class_names")?.let { a -> List(a.length()) { a.getString(it) } }
            ?: classes
        val crop = json.optJSONObject("preprocess")?.optInt("center_crop", -1) ?: -1
        check(crop == version.geometry.crop) {
            "${name(task, version)}.json expects a $crop px crop, the app prepares ${version.geometry.crop} px"
        }
        val sens = json.optJSONObject("test_sensitivity")
        val tta = json.optString("tta", "none")
        ttaViews(tta) // unknown values fail here, not halfway through a run
        ModelInfo(
            task, version, classes, names,
            tta = tta,
            temperature = json.optDouble("temperature", 1.0).toFloat(),
            architecture = json.optString("model").ifEmpty { null },
            testAccuracy = if (json.has("test_accuracy")) json.getDouble("test_accuracy").toFloat() else null,
            testSensitivity = sens?.keys()?.asSequence()?.associateWith { sens.getDouble(it).toFloat() }
                ?: emptyMap(),
        )
    }

    /**
     * A session for these settings, created on first use and run once untimed, so
     * every timed run is a warm one.
     */
    fun classifier(task: Task, version: ModelVersion, engine: Engine, threads: Int): OnnxClassifier {
        val key = "${name(task, version)}_${engine.name}_$threads"
        return sessions.getOrPut(key) {
            val crop = version.geometry.crop
            OnnxClassifier(env, modelFile(task, version).absolutePath, crop, threads, engine).also {
                try {
                    val expected = info(task, version).classes.size
                    check(it.numClasses == expected) {
                        "${name(task, version)}.onnx has ${it.numClasses} outputs, its .json lists $expected classes"
                    }
                    it.logits(FloatArray(3 * crop * crop)) // warm-up
                } catch (e: Throwable) {
                    it.close() // never cached, so close the native session here
                    throw e
                }
            }
        }
    }

    /**
     * Run one model on a prepared image (with its test-time augmentation views, if any)
     * and turn the logits into named, calibrated probabilities.
     */
    fun classify(task: Task, version: ModelVersion, engine: Engine, threads: Int, input: FloatArray): ModelResult {
        val model = classifier(task, version, engine, threads)
        val info = info(task, version)
        val views = ttaViews(info.tta)
        val inputs = views.map { (h, v) -> flipped(input, version.geometry.crop, h, v) }
        val start = System.nanoTime()
        val logits = inputs.map { model.logits(it) }
        val millis = (System.nanoTime() - start) / 1e6
        val probs = combineViews(logits, info.temperature)
        val scores = info.classes.indices.map { ClassScore(info.classes[it], info.names[it], probs[it]) }
        return ModelResult(task, version, engine, scores, millis, views.size)
    }

    /** Free sessions that don't match the given settings (e.g. after switching v1 / v2). */
    fun keepOnly(version: ModelVersion, engine: Engine, threads: Int) {
        val drop = sessions.keys.filterNot { it.contains("_${version.key}_${engine.name}_$threads") }
        for (k in drop) sessions.remove(k)?.close()
    }

    fun closeAll() {
        sessions.values.forEach { it.close() }
        sessions.clear()
    }

    override fun close() = closeAll()

    /**
     * The model as a file in private storage, copied from the APK when missing or when
     * the app was installed or updated since the copy was made. (A retrained model of
     * the same architecture has exactly the same file size, so size alone is no check.)
     */
    private fun modelFile(task: Task, version: ModelVersion): File {
        val asset = "models/${name(task, version)}.onnx"
        val dir = File(context.filesDir, "models").apply { mkdirs() }
        val file = File(dir, "${name(task, version)}.onnx")
        val stamp = File(dir, "${name(task, version)}.installed")
        val installed = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime.toString()
        val current = file.exists() && stamp.exists() && stamp.readText() == installed
        if (!current) {
            val tmp = File(dir, file.name + ".tmp")
            context.assets.open(asset).use { input -> tmp.outputStream().use { input.copyTo(it, 1 shl 20) } }
            file.delete()
            check(tmp.renameTo(file)) { "could not store $asset" }
            stamp.writeText(installed)
        }
        return file
    }

    private fun readText(path: String) = context.assets.open(path).bufferedReader().use { it.readText() }
}
