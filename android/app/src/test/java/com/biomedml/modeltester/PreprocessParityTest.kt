package com.biomedml.modeltester

import com.biomedml.modeltester.ml.ModelVersion
import com.biomedml.modeltester.ml.Preprocess
import com.biomedml.modeltester.ml.RgbImage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The app's preprocessing must give the models exactly the numbers the Python
 * pipeline gave them (Pillow LANCZOS / BILINEAR resize, torchvision CenterCrop,
 * common.to_input), starting from the same decoded pixels, for both model versions.
 */
class PreprocessParityTest {

    @Test
    fun matchesPythonBitForBit() {
        val fixtures = Fixture.all()
        assertTrue("no fixtures", fixtures.isNotEmpty())
        assertEquals("fixtures for both versions", ModelVersion.entries.toSet(), fixtures.map { it.version }.toSet())
        for (fx in fixtures) {
            val img = fx.decoded()
            assertEquals("${fx.label} decoded width", fx.decodedWidth, img.width)
            assertEquals("${fx.label} decoded height", fx.decodedHeight, img.height)
            val got = Preprocess.run(img, fx.version.geometry).tensor
            val want = fx.expectedInput()
            assertEquals("${fx.label} tensor size", want.size, got.size)
            var maxDiff = 0f
            var differing = 0
            for (i in want.indices) {
                val d = kotlin.math.abs(want[i] - got[i])
                if (d > 0f) differing++
                if (d > maxDiff) maxDiff = d
            }
            println("%-28s %dx%d  max |diff| %.3g  differing values %d of %d".format(
                fx.label, img.width, img.height, maxDiff, differing, want.size))
            assertEquals("${fx.label}: values differing from Python", 0, differing)
        }
    }

    @Test
    fun resizeSizesFollowPython() {
        val lz = Preprocess.Filter.LANCZOS
        val bl = Preprocess.Filter.BILINEAR
        // v1 (256): prepare_data.py rounds half to even: 769 * 256/512 = 384.5 -> 384
        assertEquals(Triple(384, 256, lz), Preprocess.resizePlan(769, 512, 256))
        assertEquals(Triple(385, 256, lz), Preprocess.resizePlan(770, 512, 256))
        // torchvision Resize(256) when enlarging: long side truncated, 256*200/150 = 341.33 -> 341
        assertEquals(Triple(341, 256, bl), Preprocess.resizePlan(200, 150, 256))
        assertEquals(Triple(256, 341, bl), Preprocess.resizePlan(150, 200, 256))
        assertEquals(Triple(256, 300, null), Preprocess.resizePlan(256, 300, 256))
        assertEquals(Triple(256, 256, lz), Preprocess.resizePlan(1000, 1000, 256))
        // v2 (438): 877 * 438/876 = 438.5 -> 438; 300x200 enlarged to int(438*1.5) = 657
        assertEquals(Triple(438, 438, lz), Preprocess.resizePlan(877, 876, 438))
        assertEquals(Triple(439, 438, lz), Preprocess.resizePlan(878, 876, 438))
        assertEquals(Triple(657, 438, bl), Preprocess.resizePlan(300, 200, 438))
        assertEquals(Triple(438, 500, null), Preprocess.resizePlan(438, 500, 438))
    }

    @Test
    fun centerCropRoundsHalfToEven() {
        val img = RgbImage(385, 256, IntArray(385 * 256) { it % 385 }) // pixel value = column
        // (385 - 224) / 2 = 80.5 -> 80 (Python round), not 81
        assertEquals(80, Preprocess.centerCrop(img, 224).pixels[0])
        val img2 = RgbImage(439, 438, IntArray(439 * 438) { it % 439 })
        // (439 - 384) / 2 = 27.5 -> 28 (half to even)
        assertEquals(28, Preprocess.centerCrop(img2, 384).pixels[0])
    }

    @Test
    fun jpegDraftScaleMatchesPillow() {
        // Pillow's choice, recorded by the fixture script, for every JPEG fixture
        for (fx in Fixture.all().filter { it.format == "JPEG" }) {
            assertEquals("${fx.label} draft scale", fx.draftScale,
                Preprocess.jpegDraftSampleSize(fx.originalWidth, fx.originalHeight, fx.version.geometry.shortSide))
        }
        // typical phone photo sizes. v1: 4000x3000 -> 1/8 (500x375), 1600x1200 -> 1/4
        assertEquals(8, Preprocess.jpegDraftSampleSize(4000, 3000, 256))
        assertEquals(4, Preprocess.jpegDraftSampleSize(1600, 1200, 256))
        assertEquals(1, Preprocess.jpegDraftSampleSize(300, 300, 256))
        assertEquals(1, Preprocess.jpegDraftSampleSize(200, 150, 256))
        // v2 needs more pixels: 4000x3000 -> 1/4 (1000x750), 1600x1200 -> 1/2
        assertEquals(4, Preprocess.jpegDraftSampleSize(4000, 3000, 438))
        assertEquals(2, Preprocess.jpegDraftSampleSize(1600, 1200, 438))
    }
}
