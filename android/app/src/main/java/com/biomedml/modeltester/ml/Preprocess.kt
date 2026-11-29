package com.biomedml.modeltester.ml

import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/** 8-bit RGB image, one Int per pixel as 0x00RRGGBB (alpha ignored), row by row. */
class RgbImage(val width: Int, val height: Int, val pixels: IntArray) {
    init {
        require(width > 0 && height > 0 && pixels.size == width * height) {
            "bad image ${width}x$height with ${pixels.size} pixels"
        }
    }
}

/**
 * Image preparation sizes of one model generation: the training images were stored
 * with their shorter side at [shortSide] px, and the model sees the centre [crop] x [crop].
 * v2: 438 / 384. v1: 256 / 224. Both keep the crop at 0.875 of the stored side.
 */
data class Geometry(val shortSide: Int, val crop: Int)

/** What the models get: the centre crop (for display) and the normalized NCHW tensor. */
class Prepared(val crop: RgbImage, val tensor: FloatArray, val resizedWidth: Int, val resizedHeight: Int)

/**
 * Turns decoded pixels into model input exactly like the Python pipeline the models
 * were trained and scored with (S = geometry.shortSide, C = geometry.crop):
 *
 *  1. scripts/prepare_data.py shrank every image so its shorter side is S px with
 *     Pillow's LANCZOS filter (sizes rounded half to even, like Python's round()) and
 *     saved it as a quality-95 JPEG. Images with a shorter side under S were not
 *     shrunk, and were enlarged later by torchvision's Resize(S) with Pillow's
 *     BILINEAR filter (long side truncated).
 *  2. torchvision CenterCrop(C): offsets round((size - C) / 2), half to even.
 *  3. scripts/common.to_input: (pixel - 255 * mean) / (255 * std) in float32.
 *
 * The resampling is a line-by-line port of Pillow's Resample.c (8-bit, fixed-point,
 * horizontal pass then vertical pass), so the numbers match Pillow bit for bit; the
 * JVM test PreprocessParityTest checks this against tensors made by Python.
 * Pure Kotlin, no Android classes.
 */
object Preprocess {
    // torch: tensor(MEAN) * 255 and tensor(STD) * 255, both float32.
    private val MEAN255 = floatArrayOf(0.485f * 255f, 0.456f * 255f, 0.406f * 255f)
    private val STD255 = floatArrayOf(0.229f * 255f, 0.224f * 255f, 0.225f * 255f)

    /**
     * The full pipeline in prepare_data.py + evaluation order:
     * shrink (LANCZOS) -> [JPEG quality-95 save and reload, on the phone] ->
     * enlarge small images (BILINEAR) -> centre crop -> normalise.
     * [jpegRoundTrip] is null in the JVM tests (their Python reference leaves the
     * re-save out); the app passes ImageLoader::jpegRoundTrip.
     */
    fun run(image: RgbImage, geometry: Geometry, jpegRoundTrip: ((RgbImage) -> RgbImage)? = null): Prepared {
        val stored = shrinkLikePrepareData(image, geometry.shortSide)
        val saved = jpegRoundTrip?.invoke(stored) ?: stored
        val resized = enlargeLikeEvalTransform(saved, geometry.shortSide)
        val crop = centerCrop(resized, geometry.crop)
        return Prepared(crop, normalize(crop), resized.width, resized.height)
    }

    /** prepare_data.py: LANCZOS to shorter side S, only when the image is larger. */
    fun shrinkLikePrepareData(image: RgbImage, shortSide: Int): RgbImage {
        val (w, h, filter) = resizePlan(image.width, image.height, shortSide)
        return if (filter == Filter.LANCZOS) resample(image, w, h, filter) else image
    }

    /** torchvision Resize(S) in eval_transform: only changes images with a shorter side under S. */
    fun enlargeLikeEvalTransform(image: RgbImage, shortSide: Int): RgbImage {
        val (w, h, filter) = resizePlan(image.width, image.height, shortSide)
        return if (filter == Filter.BILINEAR) resample(image, w, h, filter) else image
    }

    /** Output size and filter for an input size (null filter = no resize). */
    fun resizePlan(width: Int, height: Int, shortSide: Int): Triple<Int, Int, Filter?> {
        val short = min(width, height)
        return when {
            short > shortSide -> {
                // prepare_data.py: scale = S / min(w, h); size = round(w * scale), round(h * scale)
                val scale = shortSide.toDouble() / short
                Triple(max(1, Math.rint(width * scale).toInt()),
                       max(1, Math.rint(height * scale).toInt()), Filter.LANCZOS)
            }
            short < shortSide -> {
                // torchvision Resize(S): short side S, long = int(S * long / short)
                if (width <= height) {
                    Triple(shortSide, (shortSide.toLong() * height).toDouble().div(width).toInt(), Filter.BILINEAR)
                } else {
                    Triple((shortSide.toLong() * width).toDouble().div(height).toInt(), shortSide, Filter.BILINEAR)
                }
            }
            else -> Triple(width, height, null)
        }
    }

    /** torchvision CenterCrop: top = int(round((h - size) / 2.0)), Python rounds half to even. */
    fun centerCrop(image: RgbImage, size: Int): RgbImage {
        require(image.width >= size && image.height >= size) { "image smaller than the crop" }
        val top = Math.rint((image.height - size) / 2.0).toInt()
        val left = Math.rint((image.width - size) / 2.0).toInt()
        val out = IntArray(size * size)
        for (y in 0 until size) {
            System.arraycopy(image.pixels, (top + y) * image.width + left, out, y * size, size)
        }
        return RgbImage(size, size, out)
    }

    /** NCHW float32, channel order R, G, B. */
    fun normalize(image: RgbImage): FloatArray {
        val plane = image.width * image.height
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val p = image.pixels[i]
            out[i] = (((p shr 16) and 0xFF).toFloat() - MEAN255[0]) / STD255[0]
            out[plane + i] = (((p shr 8) and 0xFF).toFloat() - MEAN255[1]) / STD255[1]
            out[2 * plane + i] = ((p and 0xFF).toFloat() - MEAN255[2]) / STD255[2]
        }
        return out
    }

    // ------------------------------------------------------------ Pillow Resample.c port

    enum class Filter(val support: Double) {
        BILINEAR(1.0) {
            override fun weight(x: Double): Double {
                val a = if (x < 0.0) -x else x
                return if (a < 1.0) 1.0 - a else 0.0
            }
        },
        LANCZOS(3.0) {
            override fun weight(x: Double): Double =
                if (-3.0 <= x && x < 3.0) sinc(x) * sinc(x / 3) else 0.0
        };

        abstract fun weight(x: Double): Double
    }

    private fun sinc(x: Double): Double {
        if (x == 0.0) return 1.0
        val px = x * PI
        return sin(px) / px
    }

    private const val PRECISION_BITS = 32 - 8 - 2

    /** Per output pixel: first input index, number of inputs, fixed-point weights. */
    private class Coeffs(val ksize: Int, val bounds: IntArray, val kk: IntArray)

    /** precompute_coeffs() + normalize_coeffs_8bpc() for a box covering the whole input. */
    private fun coefficients(inSize: Int, outSize: Int, filter: Filter): Coeffs {
        val scale = inSize.toDouble() / outSize
        val filterscale = if (scale < 1.0) 1.0 else scale
        val support = filter.support * filterscale
        val ksize = ceil(support).toInt() * 2 + 1
        val bounds = IntArray(outSize * 2)
        val pre = DoubleArray(outSize * ksize)
        val ss = 1.0 / filterscale
        for (xx in 0 until outSize) {
            val center = (xx + 0.5) * scale
            var xmin = (center - support + 0.5).toInt()
            if (xmin < 0) xmin = 0
            var xmax = (center + support + 0.5).toInt()
            if (xmax > inSize) xmax = inSize
            xmax -= xmin
            var ww = 0.0
            val base = xx * ksize
            for (x in 0 until xmax) {
                val w = filter.weight((x + xmin - center + 0.5) * ss)
                pre[base + x] = w
                ww += w
            }
            if (ww != 0.0) for (x in 0 until xmax) pre[base + x] /= ww
            bounds[xx * 2] = xmin
            bounds[xx * 2 + 1] = xmax
        }
        val one = (1 shl PRECISION_BITS).toDouble()
        val kk = IntArray(pre.size) { i ->
            if (pre[i] < 0) (-0.5 + pre[i] * one).toInt() else (0.5 + pre[i] * one).toInt()
        }
        return Coeffs(ksize, bounds, kk)
    }

    private fun clip8(v: Int): Int = when {
        v >= (1 shl PRECISION_BITS shl 8) -> 255
        v <= 0 -> 0
        else -> v shr PRECISION_BITS
    }

    /** ImagingResampleInner for an 8-bit RGB image and a box covering the whole input. */
    fun resample(src: RgbImage, outW: Int, outH: Int, filter: Filter): RgbImage {
        if (outW == src.width && outH == src.height) return src
        val horiz = coefficients(src.width, outW, filter)
        val vert = coefficients(src.height, outH, filter)
        val needHorizontal = outW != src.width
        val needVertical = outH != src.height

        var img = src
        if (needHorizontal) {
            // Only the rows the vertical pass will read.
            val yFirst = vert.bounds[0]
            val yLast = vert.bounds[outH * 2 - 2] + vert.bounds[outH * 2 - 1]
            for (i in 0 until outH) vert.bounds[i * 2] -= yFirst
            img = horizontalPass(src, outW, yFirst, yLast - yFirst, horiz)
        }
        if (needVertical) img = verticalPass(img, outH, vert)
        return img
    }

    private fun horizontalPass(src: RgbImage, outW: Int, offset: Int, rows: Int, c: Coeffs): RgbImage {
        val out = IntArray(outW * rows)
        val half = 1 shl (PRECISION_BITS - 1)
        for (yy in 0 until rows) {
            val rowStart = (yy + offset) * src.width
            for (xx in 0 until outW) {
                val xmin = c.bounds[xx * 2]
                val xmax = c.bounds[xx * 2 + 1]
                val k = xx * c.ksize
                var s0 = half
                var s1 = half
                var s2 = half
                for (x in 0 until xmax) {
                    val p = src.pixels[rowStart + xmin + x]
                    val w = c.kk[k + x]
                    s0 += ((p shr 16) and 0xFF) * w
                    s1 += ((p shr 8) and 0xFF) * w
                    s2 += (p and 0xFF) * w
                }
                out[yy * outW + xx] = (clip8(s0) shl 16) or (clip8(s1) shl 8) or clip8(s2)
            }
        }
        return RgbImage(outW, rows, out)
    }

    private fun verticalPass(src: RgbImage, outH: Int, c: Coeffs): RgbImage {
        val w = src.width
        val out = IntArray(w * outH)
        val half = 1 shl (PRECISION_BITS - 1)
        for (yy in 0 until outH) {
            val ymin = c.bounds[yy * 2]
            val ymax = c.bounds[yy * 2 + 1]
            val k = yy * c.ksize
            for (xx in 0 until w) {
                var s0 = half
                var s1 = half
                var s2 = half
                for (y in 0 until ymax) {
                    val p = src.pixels[(y + ymin) * w + xx]
                    val wt = c.kk[k + y]
                    s0 += ((p shr 16) and 0xFF) * wt
                    s1 += ((p shr 8) and 0xFF) * wt
                    s2 += (p and 0xFF) * wt
                }
                out[yy * w + xx] = (clip8(s0) shl 16) or (clip8(s1) shl 8) or clip8(s2)
            }
        }
        return RgbImage(w, outH, out)
    }

    /**
     * Pillow's JPEG draft mode, which prepare_data.py used before resizing large JPEGs:
     * decode at 1/2, 1/4 or 1/8 size, the smallest that is still larger than the target.
     * Returns the sample size to pass to the decoder (1 = full size).
     */
    fun jpegDraftSampleSize(width: Int, height: Int, shortSide: Int): Int {
        val scale = shortSide.toDouble() / min(width, height)
        if (scale >= 1.0) return 1
        val reqW = (width * scale).toInt() + 1
        val reqH = (height * scale).toInt() + 1
        val s = min(width / reqW, height / reqH)
        for (candidate in intArrayOf(8, 4, 2, 1)) if (candidate <= s) return candidate
        return 1
    }
}
