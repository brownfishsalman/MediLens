package com.biomedml.medilens.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.biomedml.medilens.R
import com.biomedml.medilens.data.Level
import com.biomedml.medilens.data.ThemeMode

// Dheu's design language (the user's own app, dheu/android Theme.kt and the website's
// globals.css): warm "Paper" light theme with no pure white, soft faintly cool black in
// dark, teal from the logo's waves, Outfit headings and Inter text, hairline borders.
// MediLens adds an amber "check-up" pair for its three concern levels.
@Immutable
data class LensColors(
    val canvas: Color,
    val surface: Color,
    val surface2: Color,
    val line: Color,
    val ink: Color,
    val inkMuted: Color,
    val inkFaint: Color,
    val brand: Color,
    val brandStrong: Color,
    val brandSoft: Color,
    val brandInk: Color,
    val waveA: Color,
    val waveB: Color,
    val caution: Color,
    val cautionSoft: Color,
    val danger: Color,
    val dangerSoft: Color,
    val isDark: Boolean,
) {
    /** Text / icon colour and background of a concern level. */
    fun level(level: Level): Pair<Color, Color> = when (level) {
        Level.LOW -> brand to brandSoft
        Level.CHECKUP -> caution to cautionSoft
        Level.DOCTOR -> danger to dangerSoft
    }
}

val LightColors = LensColors(
    canvas = Color(0xFFEDE9E3), surface = Color(0xFFF7F5F1), surface2 = Color(0xFFE8E3DB), line = Color(0xFFDDD6CC),
    ink = Color(0xFF1E2B33), inkMuted = Color(0xFF5F6B70), inkFaint = Color(0xFF948F86),
    brand = Color(0xFF13809A), brandStrong = Color(0xFF0E5368), brandSoft = Color(0xFFD6E8EA), brandInk = Color(0xFFFFFFFF),
    waveA = Color(0xFF2BA3BF), waveB = Color(0xFF194158),
    caution = Color(0xFF9A6212), cautionSoft = Color(0xFFF3E6CC),
    danger = Color(0xFFB8322F), dangerSoft = Color(0xFFF8E6E2), isDark = false,
)

val DarkColors = LensColors(
    canvas = Color(0xFF0A0C0E), surface = Color(0xFF0F1215), surface2 = Color(0xFF1E2327), line = Color(0xFF262C31),
    ink = Color(0xFFE6ECEF), inkMuted = Color(0xFF9AA6AE), inkFaint = Color(0xFF6E7A82),
    brand = Color(0xFF2BA3BF), brandStrong = Color(0xFF5FC3D8), brandSoft = Color(0xFF12313B), brandInk = Color(0xFF03202E),
    waveA = Color(0xFFBDDEE6), waveB = Color(0xFF1589A5),
    caution = Color(0xFFE2B465), cautionSoft = Color(0xFF3A2D14),
    danger = Color(0xFFF28B8B), dangerSoft = Color(0xFF3D1A1D), isDark = true,
)

val LocalLensColors = staticCompositionLocalOf { LightColors }

/** `Lens.colors.brand` etc. */
object Lens {
    val colors: LensColors @Composable get() = LocalLensColors.current
}

private fun variable(res: Int, weight: Int) =
    Font(res, FontWeight(weight), variationSettings = FontVariation.Settings(FontVariation.weight(weight)))

val Inter = FontFamily(variable(R.font.inter, 400), variable(R.font.inter, 500), variable(R.font.inter, 600), variable(R.font.inter, 700))
val Outfit = FontFamily(variable(R.font.outfit, 500), variable(R.font.outfit, 600), variable(R.font.outfit, 700))

private val typography = Typography(
    displaySmall = TextStyle(fontFamily = Outfit, fontWeight = FontWeight.SemiBold, fontSize = 30.sp, lineHeight = 36.sp),
    headlineMedium = TextStyle(fontFamily = Outfit, fontWeight = FontWeight.SemiBold, fontSize = 27.sp, lineHeight = 33.sp),
    headlineSmall = TextStyle(fontFamily = Outfit, fontWeight = FontWeight.SemiBold, fontSize = 22.sp, lineHeight = 28.sp),
    titleLarge = TextStyle(fontFamily = Outfit, fontWeight = FontWeight.SemiBold, fontSize = 20.sp, lineHeight = 26.sp),
    titleMedium = TextStyle(fontFamily = Inter, fontWeight = FontWeight.SemiBold, fontSize = 16.sp, lineHeight = 22.sp),
    titleSmall = TextStyle(fontFamily = Inter, fontWeight = FontWeight.SemiBold, fontSize = 15.sp, lineHeight = 20.sp),
    bodyLarge = TextStyle(fontFamily = Inter, fontSize = 16.sp, lineHeight = 23.sp),
    bodyMedium = TextStyle(fontFamily = Inter, fontSize = 14.sp, lineHeight = 20.sp),
    bodySmall = TextStyle(fontFamily = Inter, fontSize = 12.sp, lineHeight = 16.sp),
    labelLarge = TextStyle(fontFamily = Inter, fontWeight = FontWeight.SemiBold, fontSize = 15.sp, lineHeight = 20.sp),
    labelMedium = TextStyle(fontFamily = Inter, fontWeight = FontWeight.Medium, fontSize = 12.sp, lineHeight = 16.sp),
    labelSmall = TextStyle(fontFamily = Inter, fontWeight = FontWeight.Medium, fontSize = 11.sp, lineHeight = 14.sp),
)

@Composable
fun isDark(mode: ThemeMode) = when (mode) {
    ThemeMode.SYSTEM -> isSystemInDarkTheme()
    ThemeMode.LIGHT -> false
    ThemeMode.DARK -> true
}

@Composable
fun MediLensTheme(mode: ThemeMode, content: @Composable () -> Unit) {
    val c = if (isDark(mode)) DarkColors else LightColors
    val scheme = if (c.isDark) {
        darkColorScheme(
            primary = c.brand, onPrimary = c.brandInk, primaryContainer = c.brandSoft, onPrimaryContainer = c.ink,
            secondary = c.brandStrong, background = c.canvas, onBackground = c.ink, surface = c.surface, onSurface = c.ink,
            surfaceVariant = c.surface2, onSurfaceVariant = c.inkMuted, surfaceContainer = c.surface,
            surfaceContainerHigh = c.surface, surfaceContainerLow = c.surface, surfaceContainerHighest = c.surface2,
            outline = c.line, outlineVariant = c.line, inverseSurface = c.ink, inverseOnSurface = c.canvas,
            inversePrimary = c.brand, error = c.danger, onError = c.brandInk, errorContainer = c.dangerSoft,
        )
    } else {
        lightColorScheme(
            primary = c.brand, onPrimary = c.brandInk, primaryContainer = c.brandSoft, onPrimaryContainer = c.ink,
            secondary = c.brandStrong, background = c.canvas, onBackground = c.ink, surface = c.surface, onSurface = c.ink,
            surfaceVariant = c.surface2, onSurfaceVariant = c.inkMuted, surfaceContainer = c.surface,
            surfaceContainerHigh = c.surface, surfaceContainerLow = c.surface, surfaceContainerHighest = c.surface2,
            outline = c.line, outlineVariant = c.line, inverseSurface = c.ink, inverseOnSurface = c.canvas,
            inversePrimary = Color(0xFF5FC3D8), error = c.danger, onError = Color.White, errorContainer = c.dangerSoft,
        )
    }
    MaterialTheme(
        colorScheme = scheme,
        typography = typography,
        shapes = Shapes(small = RoundedCornerShape(10.dp), medium = RoundedCornerShape(14.dp), large = RoundedCornerShape(20.dp)),
    ) {
        CompositionLocalProvider(LocalLensColors provides c, content = content)
    }
}
