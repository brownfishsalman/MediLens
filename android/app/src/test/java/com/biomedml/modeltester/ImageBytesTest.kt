package com.biomedml.modeltester

import com.biomedml.modeltester.ml.ImageBytes
import com.biomedml.modeltester.ml.RgbImage
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.awt.image.BufferedImage
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import javax.imageio.ImageIO

/**
 * Colour-tag removal and EXIF rotation, the parts of the phone's decoding that can be
 * checked on the PC (fixtures from scripts/make_android_fixtures.py).
 */
class ImageBytesTest {
    private fun fixture(name: String) = File(Fixture.DIR, name).readBytes()

    private fun pixels(bytes: ByteArray): RgbImage {
        val img = ImageIO.read(ByteArrayInputStream(bytes)) ?: error("ImageIO cannot read it")
        val px = img.getRGB(0, 0, img.width, img.height, null, 0, img.width)
        return RgbImage(img.width, img.height, IntArray(px.size) { px[it] and 0xFFFFFF })
    }

    @Test
    fun normalXrayLosesItsGrayProfileAndNothingElse() {
        val original = fixture("colour_icc_gray.jpeg")
        assertTrue("the NORMAL X-ray should carry an ICC profile", ImageBytes.jpegHasIcc(original))
        val stripped = ImageBytes.stripJpegIcc(original)
        assertFalse(ImageBytes.jpegHasIcc(stripped))
        assertFalse(String(stripped, 0, minOf(stripped.size, 65536), Charsets.ISO_8859_1).contains("ICC_PROFILE"))
        assertArrayEquals("stripping twice changes nothing more", stripped, ImageBytes.stripJpegIcc(stripped))
        // Same image data: the entropy-coded part after SOS is untouched.
        val tail = 4096
        assertArrayEquals(original.copyOfRange(original.size - tail, original.size),
            stripped.copyOfRange(stripped.size - tail, stripped.size))
        val a = pixels(original)
        val b = pixels(stripped)
        assertEquals(a.width, b.width)
        assertEquals(a.height, b.height)
    }

    @Test
    fun skinPngLosesGammaAndDecodesToPillowsValues() {
        val original = fixture("colour_gamma.png")
        assertTrue("expected a gAMA chunk", "gAMA" in ImageBytes.pngChunks(original))
        val stripped = ImageBytes.stripPngColour(original)
        val left = ImageBytes.pngChunks(stripped)
        assertTrue("colour chunks left: $left", left.none { it in ImageBytes.PNG_COLOUR_CHUNKS })
        assertEquals(ImageBytes.pngChunks(original).filterNot { it in ImageBytes.PNG_COLOUR_CHUNKS }, left)
        val got = pixels(stripped)
        val want = pixels(fixture("colour_gamma_pillow.png"))
        assertEquals(want.width, got.width)
        assertEquals(want.height, got.height)
        assertArrayEquals("stripped PNG must give Pillow's stored values", want.pixels, got.pixels)
    }

    @Test
    fun untaggedFilesAreUnchanged() {
        val img = BufferedImage(40, 30, BufferedImage.TYPE_INT_RGB)
        for (y in 0 until 30) for (x in 0 until 40) img.setRGB(x, y, (x * 6 shl 16) or (y * 8 shl 8) or 77)
        for (format in listOf("jpg", "png")) {
            val bytes = ByteArrayOutputStream().also { ImageIO.write(img, format, it) }.toByteArray()
            val out = if (format == "jpg") ImageBytes.stripJpegIcc(bytes) else ImageBytes.stripPngColour(bytes)
            assertArrayEquals("$format without colour tags must not change", bytes, out)
        }
    }

    @Test
    fun exifOrientationMatchesPillow() {
        val lines = File(Fixture.DIR, "orientation.txt").readLines().filter { it.isNotBlank() }
        fun parse(line: String): Pair<Int, RgbImage> {
            val f = line.trim().split(" ").map { it.toInt() }
            return f[0] to RgbImage(f[1], f[2], f.drop(3).toIntArray())
        }
        val base = parse(lines[0]).second
        for (line in lines.drop(1)) {
            val (o, want) = parse(line)
            val got = ImageBytes.applyExifOrientation(base, o)
            assertEquals("orientation $o width", want.width, got.width)
            assertEquals("orientation $o height", want.height, got.height)
            assertArrayEquals("orientation $o pixels", want.pixels, got.pixels)
        }
    }
}
