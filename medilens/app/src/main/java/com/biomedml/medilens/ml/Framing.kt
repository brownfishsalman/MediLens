package com.biomedml.medilens.ml

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * The part of a photo the person framed on the "Check this image" screen, in the pixels
 * of the decoded preview image. The frame on screen shows exactly what the model sees
 * (its 384 px centre crop); the square around it, [outerSide] wide, is what gets resized
 * to 438 px first, as in training (438 / 384 = 1.14 times the frame).
 */
data class Framing(val centerX: Float, val centerY: Float, val outerSide: Float) {
    companion object {
        /** How much bigger the resized square is than what the model sees. */
        const val OUTER_PER_FRAME = 438f / 384f

        /** No zoom or move: the whole shorter side, centred, exactly the training pipeline. */
        fun whole(width: Int, height: Int) = Framing(width / 2f, height / 2f, min(width, height).toFloat())
    }

    fun isWhole(width: Int, height: Int): Boolean =
        abs(outerSide - min(width, height)) < 0.5f && abs(centerX - width / 2f) < 0.5f && abs(centerY - height / 2f) < 0.5f

    /**
     * The shorter side to decode the photo at, so the framed square still has at least
     * [shortSide] pixels after zooming in (the preview was decoded smaller, like Pillow's draft).
     */
    fun decodeShortSide(width: Int, height: Int, shortSide: Int): Int =
        ceil(shortSide.toDouble() * min(width, height) / outerSide).toInt()

    /**
     * The framed square cut out of [image], a decode of the same photo [scale] times the
     * size of the preview the framing was made on.
     */
    fun crop(image: RgbImage, scale: Float): RgbImage {
        val side = (outerSide * scale).roundToInt().coerceIn(1, min(image.width, image.height))
        val left = (centerX * scale - side / 2f).roundToInt().coerceIn(0, image.width - side)
        val top = (centerY * scale - side / 2f).roundToInt().coerceIn(0, image.height - side)
        val out = IntArray(side * side)
        for (y in 0 until side) System.arraycopy(image.pixels, (top + y) * image.width + left, out, y * side, side)
        return RgbImage(side, side, out)
    }
}
