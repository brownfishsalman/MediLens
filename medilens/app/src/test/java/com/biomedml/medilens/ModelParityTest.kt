package com.biomedml.medilens

import ai.onnxruntime.OrtEnvironment
import com.biomedml.medilens.ml.GEOMETRY
import com.biomedml.medilens.ml.OnnxClassifier
import com.biomedml.medilens.ml.Preprocess
import com.biomedml.medilens.ml.Task
import com.biomedml.medilens.ml.combineViews
import com.biomedml.medilens.ml.flipped
import com.biomedml.medilens.ml.ttaViews
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * MediLens's code path (Kotlin preprocessing -> OnnxClassifier -> mirror views and
 * temperature -> probabilities) on the model files it ships, against Python ONNX Runtime
 * 1.32 on the same images. 1 thread on both sides; runs on the PC (x86).
 */
class ModelParityTest {

    @Test
    fun probabilitiesMatchPython() {
        val fixtures = Fixture.all()
        assertTrue("no v2 fixtures", fixtures.isNotEmpty())
        val inputs = fixtures.associate { it.name to Preprocess.run(it.decoded(), GEOMETRY).tensor }
        var worstLogit = 0f
        var worstProb = 0f
        for (task in Task.entries) {
            OnnxClassifier(env, File(modelsDir, "${task.key}_fp32.onnx").absolutePath, GEOMETRY.crop, threads = 1).use { m ->
                for (fx in fixtures) {
                    val input = inputs.getValue(fx.name)
                    val want = fx.expectedLogits().getValue(task.key)
                    val got = m.logits(input)
                    val diff = want.indices.maxOf { i -> kotlin.math.abs(want[i] - got[i]) }
                    worstLogit = maxOf(worstLogit, diff)
                    assertTrue("${task.key} ${fx.name}: logits differ by $diff", diff < 1e-4f)

                    val exp = fx.expectedProbs().getValue(task.key)
                    val views = ttaViews(exp.tta).map { (h, v) -> m.logits(flipped(input, GEOMETRY.crop, h, v)) }
                    val probs = combineViews(views, exp.temperature)
                    val pd = probs.indices.maxOf { i -> kotlin.math.abs(probs[i] - exp.probs[i]) }
                    worstProb = maxOf(worstProb, pd)
                    assertTrue("${task.key} ${fx.name}: probabilities differ by $pd", pd < 1e-5f)
                    assertEquals("${task.key} ${fx.name}: top class", exp.probs.indices.maxBy { exp.probs[it] }, probs.indices.maxBy { probs[it] })
                }
            }
        }
        println("worst logit difference %.2e, worst probability difference %.2e".format(worstLogit, worstProb))
    }

    @Test
    fun preprocessingMatchesPythonBitForBit() {
        for (fx in Fixture.all()) {
            val img = fx.decoded()
            assertEquals("${fx.name} decoded width", fx.decodedWidth, img.width)
            val got = Preprocess.run(img, GEOMETRY).tensor
            val want = fx.expectedInput()
            assertEquals("${fx.name} tensor size", want.size, got.size)
            val differing = want.indices.count { want[it] != got[it] }
            assertEquals("${fx.name}: values differing from Python", 0, differing)
        }
    }

    @Test
    fun jpegDraftScaleMatchesPillow() {
        for (fx in Fixture.all().filter { it.format == "JPEG" }) {
            assertEquals("${fx.name} draft scale", fx.draftScale,
                Preprocess.jpegDraftSampleSize(fx.originalWidth, fx.originalHeight, GEOMETRY.shortSide))
        }
    }

    companion object {
        private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
        private val modelsDir = File(System.getProperty("modelsDir") ?: error("modelsDir not set"))
    }
}
