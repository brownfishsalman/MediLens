package com.biomedml.modeltester.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.ln

/** The four models, named like the files in models/final (<key>_<version>.onnx in the app). */
enum class Task(val key: String, val title: String) {
    ROUTER("router", "Router"),
    SKIN("skin", "Skin lesions"),
    CHEST("chest_xray", "Chest X-ray"),
    BRAIN("brain_mri", "Brain MRI");

    companion object {
        val SPECIALISTS = listOf(SKIN, CHEST, BRAIN)

        /** Which specialist handles a router class; null for "other". */
        fun forRouterClass(routerClass: String): Task? = when (routerClass) {
            "skin" -> SKIN
            "chest_xray" -> CHEST
            "brain_mri" -> BRAIN
            else -> null
        }
    }
}

/**
 * The two model generations the app carries.
 *  - V2 (2026-11-26, the quality-first rebuild): ConvNeXt-Tiny style backbones, 384 x 384
 *    input, full FP32, with the test-time augmentation and calibration temperature
 *    chosen on validation images (in each model's .json).
 *  - V1 (2026-11-24): MobileNetV3-Large, 224 x 224, int8 (QAT). Kept for comparison.
 * Each generation has its own image preparation sizes, so an image is prepared once per version.
 */
enum class ModelVersion(val key: String, val label: String, val geometry: Geometry) {
    V2("v2", "v2 · FP32 384 px", Geometry(shortSide = 438, crop = 384)),
    V1("v1", "v1 · int8 224 px", Geometry(shortSide = 256, crop = 224)),
}

/**
 * ONNX Runtime's default CPU code, or the XNNPACK engine (optimized for ARM phones).
 * XNNPACK only takes the layers it supports (convolutions, matrix products, pooling...);
 * the others fall back to the CPU code on one thread.
 */
enum class Engine(val label: String) { CPU("CPU"), XNNPACK("XNNPACK") }

/** A result counts as uncertain when its top class has less than this probability. */
const val CONFIDENT = 0.8f

/** "Uncertain" rule shared by all result cards. */
fun isUncertain(scores: List<ClassScore>): Boolean = scores.maxOf { it.probability } < CONFIDENT

data class ClassScore(val key: String, val name: String, val probability: Float)

/** One model's answer for one image. */
data class ModelResult(
    val task: Task,
    val version: ModelVersion,
    val engine: Engine,
    val scores: List<ClassScore>, // in the model's class order
    val millis: Double,            // all model runs for this answer (warm)
    val views: Int,                // model runs: 1, or 2-4 with test-time augmentation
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
 * One ONNX model loaded into an ONNX Runtime session, read from a file (so a 110 MB
 * model never passes through the Java heap). Input "image" float32 [1, 3, crop, crop]
 * (Preprocess.run), output "logits" [1, classes].
 */
class OnnxClassifier(
    private val env: OrtEnvironment,
    modelPath: String,
    val crop: Int,
    val threads: Int,
    val engine: Engine,
) : AutoCloseable {
    private val session: OrtSession
    private val inputName: String
    val numClasses: Int

    init {
        val options = OrtSession.SessionOptions()
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        if (engine == Engine.XNNPACK) {
            // ONNX Runtime's advice for XNNPACK: XNNPACK gets the threads, the session
            // pool runs single-threaded and does not spin.
            options.setIntraOpNumThreads(1)
            options.addConfigEntry("session.intra_op.allow_spinning", "0")
            options.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
        } else {
            options.setIntraOpNumThreads(threads)
        }
        session = options.use { env.createSession(modelPath, it) }
        inputName = session.inputNames.first()
        val inShape = (session.inputInfo.values.first().info as ai.onnxruntime.TensorInfo).shape
        check(inShape.size == 4 && inShape[2] == crop.toLong() && inShape[3] == crop.toLong()) {
            "model input is ${inShape.contentToString()}, expected [1, 3, $crop, $crop]"
        }
        val outInfo = session.outputInfo.values.first().info as ai.onnxruntime.TensorInfo
        numClasses = outInfo.shape.last().toInt()
    }

    fun logits(input: FloatArray): FloatArray = inputTensor(input).use { logits(it) }

    /** Input tensor backed by native memory; reusable across runs (the speed test does). */
    fun inputTensor(input: FloatArray): OnnxTensor {
        require(input.size == 3 * crop * crop) { "input must be 3x${crop}x$crop" }
        val buf = ByteBuffer.allocateDirect(input.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        buf.put(input).rewind()
        val shape = longArrayOf(1, 3, crop.toLong(), crop.toLong())
        return OnnxTensor.createTensor(env, buf, shape)
    }

    fun logits(tensor: OnnxTensor): FloatArray {
        session.run(mapOf(inputName to tensor)).use { result ->
            @Suppress("UNCHECKED_CAST")
            val out = result.get(0).value as Array<FloatArray>
            return out[0]
        }
    }

    override fun close() = session.close()
}
