package com.biomedml.modeltester.ml

import java.io.ByteArrayOutputStream

/**
 * Byte-level helpers that make Android decode images the way Pillow did in
 * scripts/prepare_data.py. Pure Kotlin, so the JVM tests cover them.
 *
 * Colour tags. Pillow ignores embedded colour descriptions (ICC profiles, PNG gamma)
 * and hands over the stored values; Android converts them. That matters for this
 * project's data: every NORMAL chest X-ray in the training set carries Apple's
 * "Generic Gray Profile" (gamma 1.8) and no PNEUMONIA image does, so Android would
 * brighten exactly the normal X-rays (mid-grey 128 -> 146) and push them towards
 * pneumonia; about a quarter of the PAD-UFES-20 skin PNGs carry a gAMA chunk.
 * Removing the tags before decoding makes Android treat the file as plain sRGB and
 * return the stored values, like Pillow.
 */
object ImageBytes {
    fun isJpeg(b: ByteArray) = b.size > 3 && b[0] == 0xFF.toByte() && b[1] == 0xD8.toByte()

    fun isPng(b: ByteArray) = b.size > 8 && b[0] == 0x89.toByte() && b[1] == 'P'.code.toByte() &&
        b[2] == 'N'.code.toByte() && b[3] == 'G'.code.toByte()

    /**
     * JPEG without its ICC profile (APP2 "ICC_PROFILE" segments). Everything else,
     * including the EXIF orientation in APP1, is copied unchanged. Stops at the
     * start of the image data (SOS) and copies the rest as is.
     */
    fun stripJpegIcc(b: ByteArray): ByteArray {
        if (!isJpeg(b)) return b
        val out = ByteArrayOutputStream(b.size)
        out.write(b, 0, 2) // SOI
        var i = 2
        while (i + 4 <= b.size) {
            if (b[i] != 0xFF.toByte()) break // not a marker: corrupt, keep the rest as is
            val marker = b[i + 1].toInt() and 0xFF
            if (marker == 0xFF) { // fill byte
                out.write(0xFF)
                i++
                continue
            }
            // Markers without a length: TEM, RSTn, EOI (SOI already handled).
            if (marker == 0x01 || marker in 0xD0..0xD7 || marker == 0xD9) {
                out.write(b, i, 2)
                i += 2
                continue
            }
            val len = ((b[i + 2].toInt() and 0xFF) shl 8) or (b[i + 3].toInt() and 0xFF)
            if (len < 2 || i + 2 + len > b.size) break
            val isIcc = marker == 0xE2 && len >= 2 + 12 &&
                String(b, i + 4, 11, Charsets.ISO_8859_1) == "ICC_PROFILE" && b[i + 15] == 0.toByte()
            if (!isIcc) out.write(b, i, 2 + len)
            i += 2 + len
            if (marker == 0xDA) break // SOS: entropy-coded data follows
        }
        out.write(b, i, b.size - i)
        return out.toByteArray()
    }

    /** PNG chunks that describe colour (Pillow ignores all of them). */
    val PNG_COLOUR_CHUNKS = setOf("iCCP", "sRGB", "gAMA", "cHRM", "cICP", "mDCV", "cLLI")

    /** PNG without colour chunks; the other chunks (with their CRCs) are copied unchanged. */
    fun stripPngColour(b: ByteArray): ByteArray {
        if (!isPng(b)) return b
        val out = ByteArrayOutputStream(b.size)
        out.write(b, 0, 8)
        var i = 8
        while (i + 12 <= b.size) {
            val len = ((b[i].toInt() and 0xFF) shl 24) or ((b[i + 1].toInt() and 0xFF) shl 16) or
                ((b[i + 2].toInt() and 0xFF) shl 8) or (b[i + 3].toInt() and 0xFF)
            if (len < 0 || i + 12 + len > b.size) break
            val type = String(b, i + 4, 4, Charsets.ISO_8859_1)
            if (type !in PNG_COLOUR_CHUNKS) out.write(b, i, 12 + len)
            i += 12 + len
            if (type == "IEND") break
        }
        if (i < b.size) out.write(b, i, b.size - i)
        return out.toByteArray()
    }

    /** Names of the chunks in a PNG, for tests. */
    fun pngChunks(b: ByteArray): List<String> {
        val names = ArrayList<String>()
        var i = 8
        while (i + 12 <= b.size) {
            val len = ((b[i].toInt() and 0xFF) shl 24) or ((b[i + 1].toInt() and 0xFF) shl 16) or
                ((b[i + 2].toInt() and 0xFF) shl 8) or (b[i + 3].toInt() and 0xFF)
            names += String(b, i + 4, 4, Charsets.ISO_8859_1)
            i += 12 + len
        }
        return names
    }

    /** True if the JPEG still holds an ICC_PROFILE segment before its image data. */
    fun jpegHasIcc(b: ByteArray): Boolean = stripJpegIcc(b).size != b.size

    /**
     * Pillow's ImageOps.exif_transpose for EXIF orientation 1-8.
     *   2 FLIP_LEFT_RIGHT, 3 ROTATE_180, 4 FLIP_TOP_BOTTOM, 5 TRANSPOSE,
     *   6 ROTATE_270 (90° clockwise), 7 TRANSVERSE, 8 ROTATE_90 (90° counter-clockwise)
     */
    fun applyExifOrientation(img: RgbImage, orientation: Int): RgbImage {
        val w = img.width
        val h = img.height
        val src = img.pixels
        fun out(ow: Int, oh: Int, f: (x: Int, y: Int) -> Int) =
            RgbImage(ow, oh, IntArray(ow * oh) { k -> f(k % ow, k / ow) })
        return when (orientation) {
            2 -> out(w, h) { x, y -> src[y * w + (w - 1 - x)] }
            3 -> out(w, h) { x, y -> src[(h - 1 - y) * w + (w - 1 - x)] }
            4 -> out(w, h) { x, y -> src[(h - 1 - y) * w + x] }
            5 -> out(h, w) { x, y -> src[x * w + y] }
            6 -> out(h, w) { x, y -> src[(h - 1 - x) * w + y] }
            7 -> out(h, w) { x, y -> src[(h - 1 - x) * w + (w - 1 - y)] }
            8 -> out(h, w) { x, y -> src[x * w + (w - 1 - y)] }
            else -> img
        }
    }
}
