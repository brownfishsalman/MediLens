package com.biomedml.medilens.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.ln

/** The four v2 models, named like the files in models/final (<key>.onnx in the app). */
enum class Task(val key: String) {
    ROUTER("router"),
    SKIN("skin"),
    CHEST("chest_xray"),
    BRAIN("brain_mri");

    companion object {
        val SPECIALISTS = listOf(SKIN, CHEST, BRAIN)

        fun of(key: String): Task = entries.first { it.key == key }

        /** Which specialist handles a router class; null for "other". */
        fun forRouterClass(routerClass: String): Task? = SPECIALISTS.firstOrNull { it.key == routerClass }
    }
}

/**
 * Image preparation of the v2 models (the quality-first rebuild): training images were
 * stored with their shorter side at 438 px and the models see the centre 384 x 384.
 */
val GEOMETRY = Geometry(shortSide = 438, crop = 384)

data class ClassScore(val key: String, val probability: Float)

/** One model's answer for one image. */
data class ModelResult(
    val task: Task,
    val scores: List<ClassScore>, // in the model's class order
    val millis: Double,           // all model runs for this answer
) {
    val top: ClassScore get() = scores.maxBy { it.probability }
}

fun softmax(logits: FloatArray): FloatArray {
    val m = logits.max().toDouble()
    val e = DoubleArray(logits.size) { exp(logits[it] - m) }
    val sum = e.sum()
    return FloatArray(logits.size) { (e[it] / sum).toFloat() }
}

/**
 * Test-time augmentation, as in scripts/pipeline.torch_logits: "none" = the image only;
 * "hflip" = also its mirror image; "flips4" = also upside down and both.
 * Each view is (flip left-right, flip upside down).
 */
fun ttaViews(tta: String): List<Pair<Boolean, Boolean>> = when (tta) {
    "none" -> listOf(false to false)
    "hflip" -> listOf(false to false, true to false)
    "flips4" -> listOf(false to false, true to false, false to true, true to true)
    else -> error("unknown test-time augmentation '$tta'")
}

/** A flipped copy of an NCHW [1, 3, size, size] tensor (torch.flip on dims 3 and/or 2). */
fun flipped(input: FloatArray, size: Int, horizontal: Boolean, vertical: Boolean): FloatArray {
    if (!horizontal && !vertical) return input
    val out = FloatArray(input.size)
    val plane = size * size
    for (c in 0 until 3) for (y in 0 until size) {
        val sy = if (vertical) size - 1 - y else y
        for (x in 0 until size) {
            val sx = if (horizontal) size - 1 - x else x
            out[c * plane + y * size + x] = input[c * plane + sy * size + sx]
        }
    }
    return out
}

/**
 * Probabilities from the logits of each view, like the Python evaluation: one view ->
 * softmax(logits / T); several -> average the views' softmax outputs, then
 * softmax(log(average) / T). T (the calibration temperature) never changes the top class.
 */
fun combineViews(viewLogits: List<FloatArray>, temperature: Float): FloatArray {
    if (viewLogits.size == 1) {
        val l = viewLogits[0]
        return softmax(FloatArray(l.size) { l[it] / temperature })
    }
    val probs = viewLogits.map { softmax(it) }
    val n = probs[0].size
    val logMean = FloatArray(n) { k -> ln(probs.sumOf { it[k].toDouble() } / probs.size).toFloat() }
    return softmax(FloatArray(n) { logMean[it] / temperature })
}

/**
 * One ONNX model in an ONNX Runtime session, read from a file (so a 78 MB model never
 * passes through the Java heap). Input float32 [1, 3, crop, crop] (Preprocess.run),
 * output logits [1, classes]. Runs on ONNX Runtime's CPU code, the engine every
 * result in the report was checked with.
 */
class OnnxClassifier(
    private val env: OrtEnvironment,
    modelPath: String,
    val crop: Int,
    threads: Int,
) : AutoCloseable {
    private val session: OrtSession
    private val inputName: String
    val numClasses: Int

    init {
        val options = OrtSession.SessionOptions()
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        options.setIntraOpNumThreads(threads)
        session = options.use { env.createSession(modelPath, it) }
        inputName = session.inputNames.first()
        val inShape = (session.inputInfo.values.first().info as ai.onnxruntime.TensorInfo).shape
        check(inShape.size == 4 && inShape[2] == crop.toLong() && inShape[3] == crop.toLong()) {
            "model input is ${inShape.contentToString()}, expected [1, 3, $crop, $crop]"
        }
        val outInfo = session.outputInfo.values.first().info as ai.onnxruntime.TensorInfo
        numClasses = outInfo.shape.last().toInt()
    }

    fun logits(input: FloatArray): FloatArray {
        require(input.size == 3 * crop * crop) { "input must be 3x${crop}x$crop" }
        val buf = ByteBuffer.allocateDirect(input.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        buf.put(input).rewind()
        val shape = longArrayOf(1, 3, crop.toLong(), crop.toLong())
        OnnxTensor.createTensor(env, buf, shape).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val out = result.get(0).value as Array<FloatArray>
                return out[0]
            }
        }
    }

    override fun close() = session.close()
}
