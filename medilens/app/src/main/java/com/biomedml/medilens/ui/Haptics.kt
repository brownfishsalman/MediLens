package com.biomedml.medilens.ui

import android.content.Context
import android.os.Build
import android.os.VibrationAttributes
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.HapticFeedbackConstants
import android.view.View
import androidx.annotation.RequiresApi
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import com.biomedml.medilens.data.Level

/**
 * Every vibration in MediLens, in one place so they stay consistent:
 *
 *  - taps, ticks, toggles, confirm / reject use Android's own haptic constants, which
 *    follow the phone's "touch feedback" setting and are tuned per phone (Samsung's
 *    are crisp on the S24);
 *  - a result has its own short pattern per concern level, built from vibration
 *    "primitives" where the phone supports them (Android 11+), so it can be felt
 *    without looking: one soft double-tap for low concern, two even taps for a
 *    check-up, three firm taps for see a doctor.
 *
 * The in-app switch (Settings > Vibration) turns all of it off.
 */
class Haptics(private val view: View, private val vibrator: Vibrator?, private val enabled: Boolean) {

    private fun perform(constant: Int) {
        if (enabled) view.performHapticFeedback(constant)
    }

    /** A button or card press. */
    fun tap() = perform(HapticFeedbackConstants.KEYBOARD_TAP)

    /** A small step: a page in a pager, an analysis step, a zoom limit. */
    fun tick() = perform(
        if (Build.VERSION.SDK_INT >= 34) HapticFeedbackConstants.SEGMENT_FREQUENT_TICK else HapticFeedbackConstants.CLOCK_TICK,
    )

    fun toggle(on: Boolean) = perform(
        when {
            Build.VERSION.SDK_INT >= 34 -> if (on) HapticFeedbackConstants.TOGGLE_ON else HapticFeedbackConstants.TOGGLE_OFF
            else -> HapticFeedbackConstants.CONTEXT_CLICK
        },
    )

    fun confirm() = perform(if (Build.VERSION.SDK_INT >= 30) HapticFeedbackConstants.CONFIRM else HapticFeedbackConstants.VIRTUAL_KEY)

    fun reject() = perform(if (Build.VERSION.SDK_INT >= 30) HapticFeedbackConstants.REJECT else HapticFeedbackConstants.LONG_PRESS)

    /** A swipe crossed the point where letting go acts (swipe to delete). */
    fun threshold() = perform(
        if (Build.VERSION.SDK_INT >= 34) HapticFeedbackConstants.GESTURE_THRESHOLD_ACTIVATE else HapticFeedbackConstants.CONTEXT_CLICK,
    )

    fun longPress() = perform(HapticFeedbackConstants.LONG_PRESS)

    /** A result appeared; the pattern tells its concern level (null: not a medical answer). */
    fun result(level: Level?) {
        if (!enabled) return
        if (level == null) return tick()
        if (Build.VERSION.SDK_INT >= 30 && composed(level)) return
        if (Build.VERSION.SDK_INT >= 29 && vibrator != null) {
            val effect = when (level) {
                Level.LOW -> VibrationEffect.EFFECT_CLICK
                Level.CHECKUP -> VibrationEffect.EFFECT_DOUBLE_CLICK
                Level.DOCTOR -> VibrationEffect.EFFECT_HEAVY_CLICK
            }
            vibrate(VibrationEffect.createPredefined(effect))
            return
        }
        confirm()
    }

    @RequiresApi(30)
    private fun composed(level: Level): Boolean {
        val v = vibrator ?: return false
        // (primitive, scale 0..1, delay before it in ms)
        val steps: List<Triple<Int, Float, Int>> = when (level) {
            Level.LOW -> listOf(
                Triple(VibrationEffect.Composition.PRIMITIVE_TICK, 0.5f, 0),
                Triple(VibrationEffect.Composition.PRIMITIVE_CLICK, 0.7f, 70),
            )
            Level.CHECKUP -> listOf(
                Triple(VibrationEffect.Composition.PRIMITIVE_CLICK, 0.75f, 0),
                Triple(VibrationEffect.Composition.PRIMITIVE_CLICK, 0.75f, 130),
            )
            Level.DOCTOR -> listOf(
                Triple(VibrationEffect.Composition.PRIMITIVE_CLICK, 1f, 0),
                Triple(VibrationEffect.Composition.PRIMITIVE_CLICK, 1f, 110),
                Triple(VibrationEffect.Composition.PRIMITIVE_CLICK, 1f, 110),
            )
        }
        if (!v.areAllPrimitivesSupported(*steps.map { it.first }.toIntArray())) return false
        val c = VibrationEffect.startComposition()
        for ((p, scale, delay) in steps) c.addPrimitive(p, scale, delay)
        vibrate(c.compose())
        return true
    }

    private fun vibrate(effect: VibrationEffect) {
        val v = vibrator ?: return
        if (Build.VERSION.SDK_INT >= 33) {
            // "Touch" vibrations follow the phone's touch-feedback strength setting.
            v.vibrate(effect, VibrationAttributes.createForUsage(VibrationAttributes.USAGE_TOUCH))
        } else {
            @Suppress("DEPRECATION")
            v.vibrate(effect)
        }
    }
}

val LocalHaptics = staticCompositionLocalOf<Haptics> { error("Haptics not provided") }

private fun Context.vibrator(): Vibrator? = if (Build.VERSION.SDK_INT >= 31) {
    getSystemService(VibratorManager::class.java)?.defaultVibrator
} else {
    @Suppress("DEPRECATION")
    getSystemService(Vibrator::class.java)
}?.takeIf { it.hasVibrator() }

@Composable
fun rememberHaptics(enabled: Boolean): Haptics {
    val view = LocalView.current
    val context = LocalContext.current
    return remember(view, enabled) { Haptics(view, context.vibrator(), enabled) }
}
