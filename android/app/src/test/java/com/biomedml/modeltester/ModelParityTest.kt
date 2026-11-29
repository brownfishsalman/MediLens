package com.biomedml.modeltester

import ai.onnxruntime.OrtEnvironment
import com.biomedml.modeltester.ml.Engine
import com.biomedml.modeltester.ml.ModelVersion
import com.biomedml.modeltester.ml.OnnxClassifier
import com.biomedml.modeltester.ml.Preprocess
import com.biomedml.modeltester.ml.Task
import com.biomedml.modeltester.ml.combineViews
import com.biomedml.modeltester.ml.flipped
import com.biomedml.modeltester.ml.softmax
import com.biomedml.modeltester.ml.ttaViews
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * The app's code path (Kotlin preprocessing -> OnnxClassifier -> test-time augmentation
 * and temperature -> probabilities) on the model files the app ships, against Python
 * ONNX Runtime 1.32 on the same images. Both sides use 1 thread: an int8 model's output
 * can move by one quantization step with the thread count (seen on the v1 router), FP32
 * does not. Runs on the PC (x86); the phone runs ARM kernels, so tiny differences are
 * possible there.
 */
class ModelParityTest {

    private fun modelFile(task: Task, version: ModelVersion) = when (version) {
        ModelVersion.V2 -> File(modelsDir, "${task.key}_fp32.onnx")
        ModelVersion.V1 -> File(modelsV1Dir, "${task.key}_int8.onnx")
    }

    @Test
    fun logitsAndProbabilitiesMatchPython() {
        val fixtures = Fixture.all()
        var worstLogit = 0f
        var worstProb = 0f
        for (version in ModelVersion.entries) {
            val crop = version.geometry.crop
            val mine = fixtures.filter { it.version == version }
            val inputs = mine.associate { it.name to Preprocess.run(it.decoded(), version.geometry).tensor }
            for (task in Task.entries) {
                val key = "${task.key}_${version.key}"
                OnnxClassifier(env, modelFile(task, version).absolutePath, crop, threads = 1, engine = Engine.CPU).use { m ->
                    for (fx in mine) {
                        val input = inputs.getValue(fx.name)
                        val want = fx.expectedLogits().getValue(task.key)
                        val got = m.logits(input)
                        assertEquals("$key ${fx.name} classes", want.size, got.size)
                        val diff = want.indices.maxOf { i -> kotlin.math.abs(want[i] - got[i]) }
                        worstLogit = maxOf(worstLogit, diff)
                        println("%-16s %-22s max |logit diff| %.2e  top %d/%d".format(
                            key, fx.name, diff, argmax(got), argmax(want)))
                        assertEquals("$key ${fx.name}: top class", argmax(want), argmax(got))
                        assertTrue("$key ${fx.name}: logits differ by $diff", diff < 1e-4f)

                        if (version == ModelVersion.V2) {
                            // What the app shows: views (flipped copies) and temperature
                            val exp = fx.expectedProbs().getValue(task.key)
                            val views = ttaViews(exp.tta).map { (h, v) -> m.logits(flipped(input, crop, h, v)) }
                            val probs = combineViews(views, exp.temperature)
                            val pd = probs.indices.maxOf { i -> kotlin.math.abs(probs[i] - exp.probs[i]) }
                            worstProb = maxOf(worstProb, pd)
                            assertTrue("$key ${fx.name}: probabilities differ by $pd (tta ${exp.tta})", pd < 1e-5f)
                        }
                    }
                }
            }
        }
        println("worst logit difference %.2e, worst probability difference %.2e".format(worstLogit, worstProb))
    }

    @Test
    fun flipsMatchTorchFlip() {
        // 3 channels of 2x2: c*4 + y*2 + x
        val x = FloatArray(12) { it.toFloat() }
        val h = flipped(x, 2, horizontal = true, vertical = false)
        assertEquals(listOf(1f, 0f, 3f, 2f), h.take(4))
        val v = flipped(x, 2, horizontal = false, vertical = true)
        assertEquals(listOf(2f, 3f, 0f, 1f), v.take(4))
        val both = flipped(x, 2, horizontal = true, vertical = true)
        assertEquals(listOf(11f, 10f, 9f, 8f), both.takeLast(4))
    }

    @Test
    fun temperatureKeepsTopClass() {
        val l = floatArrayOf(2f, 1f, -1f)
        for (t in listOf(0.5f, 1f, 2f)) assertEquals(0, argmax(combineViews(listOf(l), t)))
        assertTrue(combineViews(listOf(l), 2f)[0] < combineViews(listOf(l), 1f)[0])
    }

    @Test
    fun softmaxIsAProbabilityDistribution() {
        val p = softmax(floatArrayOf(1000f, 999f, -5f)) // large values must not overflow
        assertEquals(1.0, p.sum().toDouble(), 1e-6)
        assertTrue(p[0] > p[1] && p[1] > p[2])
    }

    @Test
    fun routerClassesMapToSpecialists() {
        assertEquals(Task.SKIN, Task.forRouterClass("skin"))
        assertEquals(Task.CHEST, Task.forRouterClass("chest_xray"))
        assertEquals(Task.BRAIN, Task.forRouterClass("brain_mri"))
        assertEquals(null, Task.forRouterClass("other"))
    }

    private fun argmax(a: FloatArray) = a.indices.maxBy { a[it] }

    companion object {
        private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
        private val modelsDir = File(System.getProperty("modelsDir") ?: error("modelsDir not set"))
        private val modelsV1Dir = File(System.getProperty("modelsV1Dir") ?: error("modelsV1Dir not set"))
    }
}
