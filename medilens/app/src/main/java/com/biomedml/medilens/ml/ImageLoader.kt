package com.biomedml.medilens.ml

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.IntBuffer

/** A decoded photo plus what happened while decoding it. Sizes are after EXIF rotation. */
class LoadedImage(
    val image: RgbImage,
    val originalWidth: Int,
    val originalHeight: Int,
    val sampleSize: Int,
    val format: String,
    val strippedColourTags: Boolean,
    val rotatedByExif: Boolean = false,
)

/**
 * Decodes images the way scripts/prepare_data.py did with Pillow:
 *
 *  - Colour tags (ICC profiles, PNG gamma) are removed before decoding, so Android
 *    returns the stored values like Pillow instead of colour-converting them
 *    (see ImageBytes for why this matters for the chest X-rays).
 *  - Large JPEGs are decoded at 1/2, 1/4 or 1/8 size with libjpeg's scaled decoding,
 *    like Pillow's draft mode. BitmapFactory is used because its inSampleSize goes
 *    straight to libjpeg; ImageDecoder's target sample size can fall back to a
 *    full decode plus bilinear scaling for odd image sizes.
 *  - The EXIF orientation is applied exactly like Pillow's ImageOps.exif_transpose.
 *  - Pixels are read raw and un-premultiplied: no colour conversion, and transparent
 *    pixels keep their colour like Pillow's convert("RGB").
 * Other formats (HEIC, WebP, AVIF...) go through ImageDecoder without colour
 * conversion; Pillow could not read most of them, so there is nothing to match.
 * 16-bit and HDR images are converted to 8-bit sRGB (none in the training data).
 *
 * Known differences from Pillow, none of which occur in the training data: an
 * orientation stored only in XMP or in a PNG "Raw profile type exif" text chunk is
 * ignored (ExifInterface does not read those), and multi-picture JPEGs (MPO), which
 * Pillow decoded at full size, are decoded at draft size like other JPEGs.
 */
object ImageLoader {
    /**
     * Above this many pixels, PNGs and other non-JPEGs are decoded at reduced size
     * (every pixel costs 4 bytes in the bitmap plus 4-8 bytes in Kotlin arrays).
     */
    private const val MAX_PIXELS = 16_000_000L

    fun readBytes(resolver: ContentResolver, uri: Uri): ByteArray =
        resolver.openInputStream(uri)?.use { it.readBytes() } ?: error("Could not open the image")

    /**
     * Decode for one model generation: a large JPEG is decoded at the draft scale Pillow
     * chose for that generation's stored size ([shortSide]), so v1 and v2 can differ.
     */
    fun load(bytes: ByteArray, shortSide: Int): LoadedImage = when {
        ImageBytes.isJpeg(bytes) ->
            loadJpegOrPng("JPEG", exifOrientation(bytes), bytes.size, shortSide) { ImageBytes.stripJpegIcc(bytes) }
        ImageBytes.isPng(bytes) ->
            loadJpegOrPng("PNG", exifOrientation(bytes), bytes.size, shortSide) { ImageBytes.stripPngColour(bytes) }
        else -> loadOther(bytes)
    }

    private fun loadJpegOrPng(
        format: String, orientation: Int, originalSize: Int, shortSide: Int, strip: () -> ByteArray,
    ): LoadedImage {
        val stripped = strip()
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(stripped, 0, stripped.size, bounds)
        val w = bounds.outWidth
        val h = bounds.outHeight
        require(w > 0 && h > 0) { "Not a readable $format image" }
        val sample = if (format == "JPEG") {
            Preprocess.jpegDraftSampleSize(w, h, shortSide)
        } else {
            var s = 1
            while (w.toLong() * h / (s.toLong() * s) > MAX_PIXELS) s *= 2
            s
        }
        // 16-bit PNGs decode to RGBA_F16 whatever we ask for; those are converted to
        // 8-bit sRGB by drawing, which needs a premultiplied bitmap.
        val eightBit = bounds.outConfig == null || bounds.outConfig == Bitmap.Config.ARGB_8888
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inPremultiplied = !eightBit
            inScaled = false
        }
        val bitmap = BitmapFactory.decodeByteArray(stripped, 0, stripped.size, opts)
            ?: error("Could not decode the $format image")
        val rgb = try { rawRgb(bitmap) } finally { bitmap.recycle() }
        val oriented = ImageBytes.applyExifOrientation(rgb, orientation)
        val swapped = orientation in 5..8
        return LoadedImage(oriented, if (swapped) h else w, if (swapped) w else h, sample, format,
            strippedColourTags = stripped.size != originalSize, rotatedByExif = orientation in 2..8)
    }

    private fun loadOther(bytes: ByteArray): LoadedImage {
        var origW = 0
        var origH = 0
        var mime = "image"
        var sample = 1
        val bitmap = ImageDecoder.decodeBitmap(ImageDecoder.createSource(ByteBuffer.wrap(bytes))) { decoder, info, _ ->
            origW = info.size.width
            origH = info.size.height
            mime = info.mimeType
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            // No target colour space: 8-bit pixels stay in the file's own colour space.
            while (origW.toLong() * origH / (sample.toLong() * sample) > MAX_PIXELS) sample *= 2
            if (sample > 1) decoder.setTargetSampleSize(sample)
        }
        val rgb = try { rawRgb(bitmap) } finally { bitmap.recycle() }
        return LoadedImage(rgb, origW, origH, sample, mime.removePrefix("image/").uppercase(), false)
    }

    /**
     * 16-bit and HDR bitmaps (RGBA_F16, RGBA_1010102...) drawn into an 8-bit sRGB
     * bitmap; Android converts the colour space on the way (on Android 9 F16 is linear).
     */
    private fun toSrgb8888(bitmap: Bitmap): Bitmap {
        val out = Bitmap.createBitmap(bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888, true,
            android.graphics.ColorSpace.get(android.graphics.ColorSpace.Named.SRGB))
        android.graphics.Canvas(out).drawBitmap(bitmap, 0f, 0f, null)
        return out
    }

    private fun exifOrientation(bytes: ByteArray): Int = try {
        ExifInterface(ByteArrayInputStream(bytes))
            .getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
    } catch (e: Exception) {
        ExifInterface.ORIENTATION_NORMAL
    }

    /**
     * Where R, G and B sit in an ARGB_8888 pixel read from memory as an int. Android
     * stores the bytes R, G, B, A; Skia on a desktop (Robolectric, used for the README
     * screenshots) stores B, G, R, A. Measured once on a 1-pixel bitmap.
     */
    private val channelShifts: Triple<Int, Int, Int> by lazy {
        val probe = Bitmap.createBitmap(1, 1, Bitmap.Config.ARGB_8888)
        probe.setPixel(0, 0, 0xFF102030.toInt()) // R 0x10, G 0x20, B 0x30
        val bytes = ByteBuffer.allocate(4)
        probe.copyPixelsToBuffer(bytes)
        probe.recycle()
        val little = ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN
        fun shift(value: Int): Int {
            val index = (0 until 4).first { bytes.get(it).toInt() == value }
            return 8 * (if (little) index else 3 - index)
        }
        Triple(shift(0x10), shift(0x20), shift(0x30))
    }

    /**
     * The bitmap's stored RGB values, without the colour conversion getPixels does.
     * Copies straight into the result array (no second full-size buffer).
     */
    fun rawRgb(bitmap: Bitmap): RgbImage {
        val argb = if (bitmap.config == Bitmap.Config.ARGB_8888) bitmap else toSrgb8888(bitmap)
        try {
            val w = argb.width
            val h = argb.height
            check(argb.rowBytes == w * 4) { "unexpected row padding" }
            val px = IntArray(w * h)
            argb.copyPixelsToBuffer(IntBuffer.wrap(px))
            // Make each int 0x00RRGGBB, whatever order the bytes have in memory.
            val (rs, gs, bs) = channelShifts
            for (i in px.indices) {
                val v = px[i]
                px[i] = (((v ushr rs) and 0xFF) shl 16) or (((v ushr gs) and 0xFF) shl 8) or ((v ushr bs) and 0xFF)
            }
            return RgbImage(w, h, px)
        } finally {
            if (argb !== bitmap) argb.recycle()
        }
    }

    /**
     * The quality-95 JPEG save and reload that every training and test image went
     * through in prepare_data.py after resizing (Pillow and Android both use
     * libjpeg-turbo, quality 95, 4:2:0 chroma). Without it the skin model's answer
     * differed from the scored result on 3-6% of test images.
     */
    fun jpegRoundTrip(image: RgbImage): RgbImage {
        val bmp = toBitmap(image)
        val bytes = ByteArrayOutputStream().use { out ->
            check(bmp.compress(Bitmap.CompressFormat.JPEG, 95, out)) { "JPEG encoding failed" }
            out.toByteArray()
        }
        bmp.recycle()
        val stripped = ImageBytes.stripJpegIcc(bytes)
        val opts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inPremultiplied = false
            inScaled = false
        }
        val decoded = BitmapFactory.decodeByteArray(stripped, 0, stripped.size, opts)
            ?: error("JPEG round trip failed")
        return try { rawRgb(decoded) } finally { decoded.recycle() }
    }

    /** For showing the crop the model sees (opaque sRGB bitmap). */
    fun toBitmap(image: RgbImage): Bitmap {
        val px = IntArray(image.pixels.size) { image.pixels[it] or (0xFF shl 24) }
        return Bitmap.createBitmap(px, image.width, image.height, Bitmap.Config.ARGB_8888)
    }
}
