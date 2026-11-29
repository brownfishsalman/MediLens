package com.biomedml.medilens

import com.biomedml.medilens.ml.RgbImage
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.imageio.ImageIO

/** Expected app output for one model: its TTA, temperature and probabilities. */
class ExpectedProbs(val tta: String, val temperature: Float, val probs: FloatArray)

/**
 * Reference data written by scripts/make_android_fixtures.py (shared with Model Tester,
 * android/app/src/test/resources/fixtures). MediLens ships the v2 models only, so only
 * the v2 fixtures are used.
 */
class Fixture(
    val name: String,
    val format: String,
    val originalWidth: Int,
    val originalHeight: Int,
    val draftScale: Int,
    val decodedWidth: Int,
    val decodedHeight: Int,
) {
    private val stem = "${name}_v2"

    /** The image as Pillow decoded it (lossless PNG). */
    fun decoded(): RgbImage {
        val img = ImageIO.read(file("${stem}_decoded.png")) ?: error("cannot read $stem png")
        val px = img.getRGB(0, 0, img.width, img.height, null, 0, img.width)
        for (i in px.indices) px[i] = px[i] and 0xFFFFFF
        return RgbImage(img.width, img.height, px)
    }

    /** Python's model input, float32 little-endian. */
    fun expectedInput(): FloatArray {
        val bytes = file("${stem}_input.bin").readBytes()
        val fb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(fb.remaining()).also { fb.get(it) }
    }

    /** Python ONNX Runtime logits per task key. */
    fun expectedLogits(): Map<String, FloatArray> =
        file("${stem}_logits.txt").readLines().filter { it.isNotBlank() }.associate { line ->
            val parts = line.trim().split(" ")
            parts[0] to FloatArray(parts.size - 1) { parts[it + 1].toFloat() }
        }

    /** The probabilities the app must show per task key. */
    fun expectedProbs(): Map<String, ExpectedProbs> =
        file("${stem}_probs.txt").readLines().filter { it.isNotBlank() }.associate { line ->
            val p = line.trim().split(" ")
            p[0] to ExpectedProbs(p[1], p[2].toFloat(), FloatArray(p.size - 3) { p[it + 3].toFloat() })
        }

    private fun file(n: String) = File(DIR, n)

    companion object {
        val DIR: File = File(
            Fixture::class.java.classLoader!!.getResource("fixtures/fixtures.txt")?.toURI()
                ?: error("fixtures missing: run scripts\\make_android_fixtures.py"),
        ).parentFile ?: error("fixtures folder not found")

        fun all(): List<Fixture> = File(DIR, "fixtures.txt").readLines().filter { it.isNotBlank() }
            .map { it.split("\t") }
            .filter { it[1] == "v2" }
            .map { f -> Fixture(f[0], f[2], f[3].toInt(), f[4].toInt(), f[5].toInt(), f[6].toInt(), f[7].toInt()) }
    }
}
