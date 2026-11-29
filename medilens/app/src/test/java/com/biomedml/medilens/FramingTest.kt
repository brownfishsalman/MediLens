package com.biomedml.medilens

import com.biomedml.medilens.ml.Framing
import com.biomedml.medilens.ml.GEOMETRY
import com.biomedml.medilens.ml.Preprocess
import com.biomedml.medilens.ml.RgbImage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FramingTest {
    /** Pixel value = x + y * 10000, so a crop's corner tells where it came from. */
    private fun image(w: Int, h: Int) = RgbImage(w, h, IntArray(w * h) { (it % w) + (it / w) * 10000 })

    @Test
    fun untouchedFrameIsTheTrainingPipeline() {
        val f = Framing.whole(1000, 750)
        assertTrue(f.isWhole(1000, 750))
        assertEquals(750f, f.outerSide)
        assertFalse(Framing(500f, 380f, 750f).isWhole(1000, 750))
        assertFalse(Framing(500f, 375f, 600f).isWhole(1000, 750))
    }

    @Test
    fun cropTakesTheFramedSquare() {
        val img = image(1000, 750)
        val sq = Framing(300f, 400f, 200f).crop(img, 1f)
        assertEquals(200, sq.width)
        assertEquals(200, sq.height)
        assertEquals(200 + 300 * 10000, sq.pixels[0]) // left 200, top 300
    }

    @Test
    fun cropStaysInsideTheImage() {
        val sq = Framing(20f, 20f, 200f).crop(image(1000, 750), 1f)
        assertEquals(0, sq.pixels[0]) // pushed to the corner, never outside
    }

    @Test
    fun cropFollowsALargerDecode() {
        // The same photo decoded twice as large: the same region, twice the pixels.
        val sq = Framing(300f, 400f, 200f).crop(image(2000, 1500), 2f)
        assertEquals(400, sq.width)
        assertEquals(400 + 600 * 10000, sq.pixels[0])
    }

    @Test
    fun zoomingInAsksForASharperDecode() {
        val f = Framing(500f, 375f, 250f) // 3x zoom on a 1000 x 750 preview
        assertEquals(1314, f.decodeShortSide(1000, 750, GEOMETRY.shortSide)) // 438 * 750 / 250
        assertEquals(438, Framing.whole(1000, 750).decodeShortSide(1000, 750, GEOMETRY.shortSide))
    }

    @Test
    fun framedSquareBecomesAModelInput() {
        val sq = Framing(500f, 375f, 600f).crop(image(1000, 750), 1f)
        val prepared = Preprocess.run(sq, GEOMETRY)
        assertEquals(438, prepared.resizedWidth)
        assertEquals(438, prepared.resizedHeight)
        assertEquals(3 * 384 * 384, prepared.tensor.size)
    }
}
