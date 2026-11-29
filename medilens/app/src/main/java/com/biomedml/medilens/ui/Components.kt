package com.biomedml.medilens.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.EaseOutCubic
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.slideInVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.biomedml.medilens.LocalApp
import com.biomedml.medilens.data.Category
import com.biomedml.medilens.data.Confidence
import com.biomedml.medilens.data.Level
import com.biomedml.medilens.ui.theme.Lens
import kotlinx.coroutines.delay
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

// ---- the mark --------------------------------------------------------------------

private val LogoTeal = Color(0xFF13809A)
private val LogoPaper = Color(0xFFF7F5F1)

/**
 * The MediLens mark as the launcher shows it: a magnifying glass with a medical cross on
 * a teal tile. Same geometry as res/drawable/ic_logo.xml (the central 72 of the 108 icon
 * grid, glass at 0.8 scale). [animated] lets the glass drift in a small circle, as if
 * searching, for moments when MediLens is working.
 */
@Composable
fun LogoMark(size: Dp, modifier: Modifier = Modifier, animated: Boolean = false) {
    val phase = if (animated) {
        val t = rememberInfiniteTransition(label = "search")
        t.animateFloat(0f, (2 * PI).toFloat(), infiniteRepeatable(tween(2200, easing = LinearEasing)), label = "phase").value
    } else 0f
    Canvas(modifier.size(size)) {
        val u = this.size.minDimension / 72f
        fun p(v: Float) = (v - 18f) * u
        drawRoundRect(LogoTeal, cornerRadius = CornerRadius(22f * u))
        val drift = if (animated) 2.4f * u else 0f
        translate(cos(phase) * drift, sin(phase) * drift) {
            scale(0.8f, pivot = Offset(p(54f), p(54f))) {
                drawLine(Color.White, Offset(p(63.2f), p(63.2f)), Offset(p(78.2f), p(78.2f)), strokeWidth = 8.5f * u, cap = StrokeCap.Round)
                val glass = Offset(p(48f), p(48f))
                drawCircle(LogoPaper, radius = 19f * u, center = glass)
                drawCircle(Color.White, radius = 19f * u, center = glass, style = Stroke(5f * u))
                drawRoundRect(LogoTeal, topLeft = Offset(p(44f), p(37f)), size = Size(8f * u, 22f * u), cornerRadius = CornerRadius(2.5f * u))
                drawRoundRect(LogoTeal, topLeft = Offset(p(37f), p(44f)), size = Size(22f * u, 8f * u), cornerRadius = CornerRadius(2.5f * u))
            }
        }
    }
}

@Composable
fun Wordmark(modifier: Modifier = Modifier) {
    Row(modifier, verticalAlignment = Alignment.CenterVertically) {
        LogoMark(30.dp)
        Spacer(Modifier.width(10.dp))
        Text("MediLens", style = MaterialTheme.typography.titleLarge, color = Lens.colors.ink)
    }
}

// ---- touch -----------------------------------------------------------------------

/** Pressed things sink a little and spring back, like Dheu's cards. */
@Composable
fun Modifier.pressScale(interaction: MutableInteractionSource, pressed: Float = 0.97f): Modifier {
    val isPressed by interaction.collectIsPressedAsState()
    val scale by animateFloatAsState(
        if (isPressed) pressed else 1f,
        spring(dampingRatio = 0.55f, stiffness = Spring.StiffnessMedium),
        label = "press",
    )
    return graphicsLayer { scaleX = scale; scaleY = scale }
}

private val ButtonShape = RoundedCornerShape(14.dp)

@Composable
fun PrimaryButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    icon: ImageVector? = null,
    enabled: Boolean = true,
    loading: Boolean = false,
    big: Boolean = false,
) {
    val c = Lens.colors
    val haptics = LocalHaptics.current
    val interaction = remember { MutableInteractionSource() }
    Button(
        onClick = { haptics.tap(); onClick() },
        enabled = enabled && !loading,
        shape = ButtonShape,
        interactionSource = interaction,
        colors = ButtonDefaults.buttonColors(
            containerColor = c.brand, contentColor = c.brandInk,
            disabledContainerColor = c.brand.copy(alpha = 0.5f), disabledContentColor = c.brandInk,
        ),
        contentPadding = PaddingValues(horizontal = 20.dp, vertical = if (big) 16.dp else 12.dp),
        modifier = modifier.pressScale(interaction),
    ) { ButtonContent(text, icon, loading, c.brandInk, big) }
}

@Composable
fun SecondaryButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    icon: ImageVector? = null,
    enabled: Boolean = true,
    big: Boolean = false,
    danger: Boolean = false,
) {
    val c = Lens.colors
    val haptics = LocalHaptics.current
    val interaction = remember { MutableInteractionSource() }
    val fg = if (danger) c.danger else c.ink
    Button(
        onClick = { haptics.tap(); onClick() },
        enabled = enabled,
        shape = ButtonShape,
        interactionSource = interaction,
        border = BorderStroke(1.dp, if (danger) c.dangerSoft else c.line),
        colors = ButtonDefaults.buttonColors(
            containerColor = if (danger) c.dangerSoft else c.surface, contentColor = fg,
            disabledContainerColor = c.surface, disabledContentColor = c.inkFaint,
        ),
        contentPadding = PaddingValues(horizontal = 20.dp, vertical = if (big) 16.dp else 12.dp),
        modifier = modifier.pressScale(interaction),
    ) { ButtonContent(text, icon, false, fg, big) }
}

@Composable
private fun RowScope.ButtonContent(text: String, icon: ImageVector?, loading: Boolean, color: Color, big: Boolean) {
    if (loading) {
        CircularProgressIndicator(Modifier.size(18.dp), color = color, strokeWidth = 2.dp)
        Spacer(Modifier.width(10.dp))
    } else if (icon != null) {
        Icon(icon, null, Modifier.size(if (big) 22.dp else 18.dp))
        Spacer(Modifier.width(10.dp))
    }
    Text(text, style = if (big) MaterialTheme.typography.titleMedium else MaterialTheme.typography.labelLarge, maxLines = 1)
}

/** A surface card with a hairline border, as in Dheu; tappable when [onClick] is set. */
@Composable
fun LensCard(
    modifier: Modifier = Modifier,
    onClick: (() -> Unit)? = null,
    color: Color = Lens.colors.surface,
    border: Color = Lens.colors.line,
    padding: Dp = 16.dp,
    content: @Composable ColumnScope.() -> Unit,
) {
    val haptics = LocalHaptics.current
    val interaction = remember { MutableInteractionSource() }
    val shape = RoundedCornerShape(20.dp)
    Column(
        modifier
            .then(if (onClick != null) Modifier.pressScale(interaction, 0.98f) else Modifier)
            .clip(shape)
            .background(color)
            .border(1.dp, border, shape)
            .then(
                if (onClick != null) {
                    Modifier.clickable(interaction, indication = androidx.compose.material3.ripple(), role = Role.Button) {
                        haptics.tap(); onClick()
                    }
                } else Modifier,
            )
            .padding(padding),
        content = content,
    )
}

@Composable
fun IconAction(icon: ImageVector, description: String, onClick: () -> Unit, tint: Color = Lens.colors.ink) {
    val haptics = LocalHaptics.current
    IconButton(onClick = { haptics.tap(); onClick() }) { Icon(icon, description, tint = tint, modifier = Modifier.size(24.dp)) }
}

@Composable
fun SwitchRow(icon: ImageVector, title: String, subtitle: String?, checked: Boolean, onChange: (Boolean) -> Unit) {
    val c = Lens.colors
    val haptics = LocalHaptics.current
    Row(
        Modifier
            .fillMaxWidth()
            .clickable(role = Role.Switch) { haptics.toggle(!checked); onChange(!checked) }
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        IconBadge(icon)
        Spacer(Modifier.width(14.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleSmall, color = c.ink)
            if (subtitle != null) Text(subtitle, style = MaterialTheme.typography.bodySmall, color = c.inkMuted)
        }
        Spacer(Modifier.width(12.dp))
        Switch(
            checked = checked,
            onCheckedChange = { haptics.toggle(it); onChange(it) },
            colors = SwitchDefaults.colors(
                checkedTrackColor = c.brand, checkedThumbColor = c.brandInk,
                uncheckedTrackColor = c.surface2, uncheckedThumbColor = c.inkFaint, uncheckedBorderColor = c.line,
            ),
        )
    }
}

@Composable
fun NavRow(icon: ImageVector, title: String, subtitle: String? = null, danger: Boolean = false, onClick: () -> Unit) {
    val c = Lens.colors
    val haptics = LocalHaptics.current
    Row(
        Modifier
            .fillMaxWidth()
            .clickable(role = Role.Button) { haptics.tap(); onClick() }
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        IconBadge(icon, tint = if (danger) c.danger else c.brand, background = if (danger) c.dangerSoft else c.brandSoft)
        Spacer(Modifier.width(14.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleSmall, color = if (danger) c.danger else c.ink)
            if (subtitle != null) Text(subtitle, style = MaterialTheme.typography.bodySmall, color = c.inkMuted)
        }
        if (!danger) Icon(Icons.ChevronRight, null, tint = c.inkFaint, modifier = Modifier.size(20.dp))
    }
}

@Composable
fun IconBadge(icon: ImageVector, size: Dp = 36.dp, tint: Color = Lens.colors.brand, background: Color = Lens.colors.brandSoft) {
    Box(Modifier.size(size).clip(CircleShape).background(background), contentAlignment = Alignment.Center) {
        Icon(icon, null, tint = tint, modifier = Modifier.size(size * 0.55f))
    }
}

// ---- structure -------------------------------------------------------------------

/** Dheu's top bar: surface, title, back chevron, hairline below. Draws under the status bar. */
@Composable
fun TopBar(title: String, onBack: (() -> Unit)?, subtitle: String? = null, actions: @Composable RowScope.() -> Unit = {}) {
    val c = Lens.colors
    Column(Modifier.background(c.surface).statusBarsPadding()) {
        Row(Modifier.fillMaxWidth().height(56.dp).padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            if (onBack != null) IconAction(Icons.ChevronLeft, "Back", onBack) else Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f).padding(horizontal = 4.dp)) {
                Text(title, style = MaterialTheme.typography.titleMedium, color = c.ink, maxLines = 1, overflow = TextOverflow.Ellipsis)
                if (subtitle != null) Text(subtitle, style = MaterialTheme.typography.bodySmall, color = c.inkMuted, maxLines = 1)
            }
            actions()
        }
        HorizontalDivider(color = c.line)
    }
}

/** A tab's big title, under the status bar. */
@Composable
fun PageTitle(title: String, subtitle: String? = null) {
    Column(Modifier.statusBarsPadding().padding(start = 20.dp, end = 20.dp, top = 18.dp, bottom = 8.dp)) {
        Text(title, style = MaterialTheme.typography.headlineMedium, color = Lens.colors.ink)
        if (subtitle != null) {
            Spacer(Modifier.height(2.dp))
            Text(subtitle, style = MaterialTheme.typography.bodyMedium, color = Lens.colors.inkMuted)
        }
    }
}

@Composable
fun SectionTitle(text: String, modifier: Modifier = Modifier) {
    Text(
        text.uppercase(),
        style = MaterialTheme.typography.labelMedium,
        color = Lens.colors.inkMuted,
        letterSpacing = 1.5.sp,
        modifier = modifier.padding(horizontal = 20.dp, vertical = 8.dp),
    )
}

/** Fades and rises into place, [index] steps after the screen appears (only when [animate]). */
@Composable
fun Appear(index: Int, animate: Boolean, content: @Composable () -> Unit) {
    var visible by rememberSaveable { mutableStateOf(!animate) }
    LaunchedEffect(Unit) {
        if (!visible) {
            delay(90L + index * 70L)
            visible = true
        }
    }
    AnimatedVisibility(
        visible,
        enter = fadeIn(tween(320)) + slideInVertically(tween(420, easing = EaseOutCubic)) { it / 5 },
    ) { content() }
}

@Composable
fun ConfirmDialog(title: String, text: String, confirm: String, onConfirm: () -> Unit, onDismiss: () -> Unit) {
    val c = Lens.colors
    val haptics = LocalHaptics.current
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = c.surface,
        title = { Text(title, style = MaterialTheme.typography.titleLarge, color = c.ink) },
        text = { Text(text, color = c.inkMuted, style = MaterialTheme.typography.bodyMedium) },
        confirmButton = {
            TextButton(onClick = { haptics.confirm(); onDismiss(); onConfirm() }) {
                Text(confirm, color = c.danger, fontWeight = FontWeight.SemiBold)
            }
        },
        dismissButton = { TextButton(onClick = { haptics.tap(); onDismiss() }) { Text("Cancel", color = c.inkMuted) } },
    )
}

// ---- results ---------------------------------------------------------------------

fun Level.icon(): ImageVector = when (this) {
    Level.LOW -> Icons.CircleCheck
    Level.CHECKUP -> Icons.Calendar
    Level.DOCTOR -> Icons.Stethoscope
}

fun Category.icon(): ImageVector = when (this) {
    Category.SKIN -> Icons.Spot
    Category.CHEST -> Icons.Lungs
    Category.BRAIN -> Icons.Brain
}

@Composable
fun LevelPill(level: Level, modifier: Modifier = Modifier) {
    val (fg, bg) = Lens.colors.level(level)
    val fgA by animateColorAsState(fg, tween(300), label = "fg")
    val bgA by animateColorAsState(bg, tween(300), label = "bg")
    Row(
        modifier.clip(CircleShape).background(bgA).padding(start = 10.dp, end = 14.dp, top = 6.dp, bottom = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(level.icon(), null, tint = fgA, modifier = Modifier.size(18.dp))
        Spacer(Modifier.width(8.dp))
        Text(level.label, style = MaterialTheme.typography.labelLarge, color = fgA)
    }
}

@Composable
fun LevelDot(level: Level, size: Dp = 10.dp) {
    Box(Modifier.size(size).clip(CircleShape).background(Lens.colors.level(level).first))
}

/** Three bars that fill in to show how sure MediLens is. */
@Composable
fun ConfidenceMeter(confidence: Confidence, animate: Boolean, modifier: Modifier = Modifier) {
    val c = Lens.colors
    var shown by remember { mutableStateOf(if (animate) 0 else confidence.bars) }
    LaunchedEffect(confidence) {
        if (animate) {
            shown = 0
            for (i in 1..confidence.bars) {
                delay(if (i == 1) 380 else 140)
                shown = i
            }
        } else shown = confidence.bars
    }
    Row(modifier, verticalAlignment = Alignment.CenterVertically) {
        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            for (i in 1..3) {
                val color by animateColorAsState(if (i <= shown) c.brand else c.surface2, tween(260), label = "bar$i")
                Box(Modifier.width(22.dp).height(8.dp).clip(CircleShape).background(color))
            }
        }
        Spacer(Modifier.width(12.dp))
        Text(confidence.label, style = MaterialTheme.typography.bodyMedium, color = c.inkMuted)
    }
}

/** The image a check looked at, loaded from the phone's storage. */
@Composable
fun CheckImage(id: String, modifier: Modifier = Modifier) {
    val app = LocalApp.current
    val image by produceState(app.cachedImage(id), id) { if (value == null) value = app.image(id) }
    Box(modifier.background(Lens.colors.surface2)) {
        image?.let { Image(it, null, contentScale = ContentScale.Crop, modifier = Modifier.matchParentSize()) }
    }
}

/** A small chip naming the kind of image. */
@Composable
fun CategoryChip(category: Category, modifier: Modifier = Modifier) {
    val c = Lens.colors
    Row(
        modifier.clip(CircleShape).background(c.surface2).padding(start = 8.dp, end = 12.dp, top = 5.dp, bottom = 5.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(category.icon(), null, tint = c.inkMuted, modifier = Modifier.size(16.dp))
        Spacer(Modifier.width(6.dp))
        Text(category.label, style = MaterialTheme.typography.labelMedium, color = c.inkMuted)
    }
}
