package com.biomedml.medilens.ml

import ai.onnxruntime.OrtEnvironment
import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.File

/**
 * One model's settings and test-set scores, from its .json next to the .onnx: class
 * order, test-time augmentation and calibration temperature (chosen on validation
 * images), and how often each class was recognised on the test set.
 */
class ModelInfo(
    val task: Task,
    val classes: List<String>,
    val tta: String,
    val temperature: Float,
    val testSensitivity: Map<String, Float>,
)

/**
 * Loads the models from the app's assets (assets/models/<task>.onnx, copied from
 * models/final at build time) and keeps their sessions. The first use of a model copies
 * it from the APK to private storage, so ONNX Runtime reads it from a file.
 * Not thread-safe: the view model calls it from one worker thread.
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
    private val sessions = HashMap<Task, OnnxClassifier>()
    private val infos = HashMap<Task, ModelInfo>()

    /** Up to 4 threads (typically the phone's fast cores). */
    private val threads = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)

    fun info(task: Task): ModelInfo = infos.getOrPut(task) {
        val json = JSONObject(readText("models/${task.key}.json"))
        val classes = json.getJSONArray("classes").let { a -> List(a.length()) { a.getString(it) } }
        val crop = json.optJSONObject("preprocess")?.optInt("center_crop", -1) ?: -1
        check(crop == GEOMETRY.crop) { "${task.key}.json expects a $crop px crop, the app prepares ${GEOMETRY.crop} px" }
        val sens = json.optJSONObject("test_sensitivity")
        val tta = json.optString("tta", "none")
        ttaViews(tta) // unknown values fail here, not halfway through a check
        ModelInfo(
            task, classes,
            tta = tta,
            temperature = json.optDouble("temperature", 1.0).toFloat(),
            testSensitivity = sens?.keys()?.asSequence()?.associateWith { sens.getDouble(it).toFloat() } ?: emptyMap(),
        )
    }

    /** The session for a model, created (and run once, untimed) on first use. */
    fun classifier(task: Task): OnnxClassifier = sessions.getOrPut(task) {
        OnnxClassifier(env, modelFile(task).absolutePath, GEOMETRY.crop, threads).also {
            try {
                val expected = info(task).classes.size
                check(it.numClasses == expected) { "${task.key}.onnx has ${it.numClasses} outputs, its .json lists $expected classes" }
                it.logits(FloatArray(3 * GEOMETRY.crop * GEOMETRY.crop)) // warm-up
            } catch (e: Throwable) {
                it.close()
                throw e
            }
        }
    }

    /** Run one model on a prepared image (with its test-time augmentation views) -> calibrated probabilities. */
    fun classify(task: Task, input: FloatArray): ModelResult {
        val model = classifier(task)
        val info = info(task)
        val start = System.nanoTime()
        val logits = ttaViews(info.tta).map { (h, v) -> model.logits(flipped(input, GEOMETRY.crop, h, v)) }
        val millis = (System.nanoTime() - start) / 1e6
        val probs = combineViews(logits, info.temperature)
        return ModelResult(task, info.classes.indices.map { ClassScore(info.classes[it], probs[it]) }, millis)
    }

    override fun close() {
        sessions.values.forEach { it.close() }
        sessions.clear()
    }

    /**
     * The model as a file in private storage, copied from the APK when missing or when
     * the app was installed or updated since the copy was made.
     */
    private fun modelFile(task: Task): File {
        val dir = File(context.filesDir, "models").apply { mkdirs() }
        val file = File(dir, "${task.key}.onnx")
        val stamp = File(dir, "${task.key}.installed")
        val installed = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime.toString()
        val current = file.exists() && stamp.exists() && stamp.readText() == installed
        if (!current) {
            val tmp = File(dir, file.name + ".tmp")
            context.assets.open("models/${task.key}.onnx").use { input -> tmp.outputStream().use { input.copyTo(it, 1 shl 20) } }
            file.delete()
            check(tmp.renameTo(file)) { "could not store ${task.key}.onnx" }
            stamp.writeText(installed)
        }
        return file
    }

    private fun readText(path: String) = context.assets.open(path).bufferedReader().use { it.readText() }
}
