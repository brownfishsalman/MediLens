package com.biomedml.medilens.ui.screens

import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animate
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.biomedml.medilens.LocalApp
import com.biomedml.medilens.Photo
import com.biomedml.medilens.Stage
import com.biomedml.medilens.ml.Framing
import com.biomedml.medilens.ui.IconBadge
import com.biomedml.medilens.ui.Icons
import com.biomedml.medilens.ui.LocalHaptics
import com.biomedml.medilens.ui.PrimaryButton
import com.biomedml.medilens.ui.SecondaryButton
import com.biomedml.medilens.ui.TopBar
import com.biomedml.medilens.ui.theme.Lens
import kotlinx.coroutines.launch
import kotlin.math.min
import kotlin.math.roundToInt

/** The frame takes this share of the viewport; the square around it (x 438/384) must fit too. */
private const val FRAME = 0.84f

@Composable
fun FrameScreen(onBack: () -> Unit, onChecking: () -> Unit) {
    val app = LocalApp.current
    val stage by app.stage.collectAsStateWithLifecycle()
    // Keep showing the photo while the screen fades out after "Check".
    var photo by remember { mutableStateOf<Photo?>(null) }
    LaunchedEffect(stage) { (stage as? Stage.Framing)?.let { photo = it.photo } }
    BackHandler { onBack() }

    Column(Modifier.fillMaxSize()) {
        TopBar("Check this image", onBack)
        val failed = stage as? Stage.Failed
        Crossfade(
            targetState = when {
                failed != null -> 2
                photo == null -> 0
                else -> 1
            },
            label = "frame",
        ) { s ->
            when (s) {
                0 -> Opening()
                1 -> photo?.let { p -> FrameEditor(p) { framing -> app.check(framing); onChecking() } }
                else -> Problem(failed?.message ?: "", onBack)
            }
        }
    }
}

@Composable
private fun Opening() {
    val c = Lens.colors
    Column(Modifier.fillMaxSize().padding(16.dp)) {
        Box(
            Modifier.fillMaxWidth().aspectRatio(1f).clip(RoundedCornerShape(24.dp)).background(c.surface2),
            contentAlignment = Alignment.Center,
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                CircularProgressIndicator(color = c.brand, strokeWidth = 3.dp, modifier = Modifier.size(30.dp))
                Spacer(Modifier.height(12.dp))
                Text("Opening your photo…", style = MaterialTheme.typography.bodyMedium, color = c.inkMuted)
            }
        }
    }
}

@Composable
private fun Problem(message: String, onBack: () -> Unit) {
    val c = Lens.colors
    val haptics = LocalHaptics.current
    LaunchedEffect(Unit) { haptics.reject() }
    Column(
        Modifier.fillMaxSize().padding(32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        IconBadge(Icons.Triangle, size = 64.dp, tint = c.danger, background = c.dangerSoft)
        Spacer(Modifier.height(16.dp))
        Text(message, style = MaterialTheme.typography.bodyLarge, color = c.inkMuted, textAlign = TextAlign.Center)
        Spacer(Modifier.height(20.dp))
        SecondaryButton("Choose another image", onBack)
    }
}

@Composable
private fun FrameEditor(photo: Photo, onCheck: (Framing) -> Unit) {
    val c = Lens.colors
    val haptics = LocalHaptics.current
    val scope = rememberCoroutineScope()
    val w = photo.image.width.toFloat()
    val h = photo.image.height.toFloat()
    val short = min(w, h)
    val bitmap = remember(photo) { photo.preview.asImageBitmap() }

    var viewport by remember { mutableFloatStateOf(0f) }
    // zoom 1 = the whole shorter side in the square around the frame, exactly what the
    // model would see without framing; the frame centre is (cx, cy) in image pixels.
    var zoom by remember { mutableFloatStateOf(1f) }
    var cx by remember { mutableFloatStateOf(w / 2f) }
    var cy by remember { mutableFloatStateOf(h / 2f) }
    // Screen pixels per image pixel at zoom 1. Reads [viewport] live: the gesture
    // handlers below are created once, before the first layout.
    fun minScale() = viewport * FRAME * Framing.OUTER_PER_FRAME / short
    fun clamp() {
        val half = short / (2f * zoom)
        cx = cx.coerceIn(half, w - half)
        cy = cy.coerceIn(half, h - half)
    }
    val changed = zoom > 1.001f || kotlin.math.abs(cx - w / 2f) > 0.5f || kotlin.math.abs(cy - h / 2f) > 0.5f

    fun animateTo(toZoom: Float, toCx: Float, toCy: Float) {
        val fz = zoom
        val fx = cx
        val fy = cy
        scope.launch {
            animate(0f, 1f, animationSpec = spring(dampingRatio = 0.85f, stiffness = Spring.StiffnessMediumLow)) { t, _ ->
                zoom = fz + (toZoom - fz) * t
                cx = fx + (toCx - fx) * t
                cy = fy + (toCy - fy) * t
                clamp()
            }
        }
    }

    Column(Modifier.fillMaxSize()) {
        Spacer(Modifier.height(16.dp))
        Box(
            Modifier
                .padding(horizontal = 16.dp)
                .fillMaxWidth()
                .aspectRatio(1f)
                .clip(RoundedCornerShape(24.dp))
                .background(Color.Black)
                .onSizeChanged { viewport = it.width.toFloat() }
                .pointerInput(photo) {
                    detectTapGestures(onDoubleTap = { pos ->
                        if (photo.maxZoom <= 1f) return@detectTapGestures
                        haptics.tick()
                        if (zoom > 1.05f) {
                            animateTo(1f, w / 2f, h / 2f)
                        } else {
                            val s = minScale() * zoom
                            animateTo(
                                min(2.5f, photo.maxZoom),
                                cx + (pos.x - size.width / 2f) / s,
                                cy + (pos.y - size.height / 2f) / s,
                            )
                        }
                    })
                }
                .pointerInput(photo) {
                    detectTransformGestures { centroid, pan, gestureZoom, _ ->
                        val oldZoom = zoom
                        val newZoom = (zoom * gestureZoom).coerceIn(1f, photo.maxZoom)
                        val oldScale = minScale() * oldZoom
                        val newScale = minScale() * newZoom
                        // Keep the point under the fingers in place while zooming, then move with them.
                        val vx = centroid.x - size.width / 2f
                        val vy = centroid.y - size.height / 2f
                        val ix = cx + vx / oldScale
                        val iy = cy + vy / oldScale
                        cx = ix - (vx + pan.x) / newScale
                        cy = iy - (vy + pan.y) / newScale
                        zoom = newZoom
                        clamp()
                        val hitMax = newZoom >= photo.maxZoom && oldZoom < photo.maxZoom && photo.maxZoom > 1f
                        val hitMin = newZoom <= 1f && oldZoom > 1f
                        if (hitMax || hitMin) haptics.tick()
                    }
                },
        ) {
            Canvas(Modifier.fillMaxSize()) {
                val v = size.width
                val scale = minScale() * zoom
                drawImage(
                    bitmap,
                    srcOffset = IntOffset.Zero,
                    srcSize = IntSize(bitmap.width, bitmap.height),
                    dstOffset = IntOffset((v / 2f - cx * scale).roundToInt(), (v / 2f - cy * scale).roundToInt()),
                    dstSize = IntSize((w * scale).roundToInt(), (h * scale).roundToInt()),
                    filterQuality = FilterQuality.Medium,
                )
                // Dim everything outside the frame; the frame is exactly what the model sees.
                val f = v * FRAME
                val l = (v - f) / 2f
                val r = 18.dp.toPx()
                val scrim = Path().apply {
                    fillType = PathFillType.EvenOdd
                    addRect(Rect(0f, 0f, v, v))
                    addRoundRect(RoundRect(l, l, l + f, l + f, CornerRadius(r)))
                }
                drawPath(scrim, Color.Black.copy(alpha = 0.55f))
                drawRoundRect(
                    Color.White, topLeft = Offset(l, l), size = Size(f, f), cornerRadius = CornerRadius(r),
                    style = Stroke(2.dp.toPx()),
                )
            }
            androidx.compose.animation.AnimatedVisibility(
                changed,
                enter = fadeIn() + scaleIn(initialScale = 0.8f),
                exit = fadeOut() + scaleOut(targetScale = 0.8f),
                modifier = Modifier.align(Alignment.TopEnd).padding(12.dp),
            ) {
                Row(
                    Modifier
                        .clip(CircleShape)
                        .background(Color.Black.copy(alpha = 0.55f))
                        .clickable { haptics.tap(); animateTo(1f, w / 2f, h / 2f) }
                        .padding(horizontal = 12.dp, vertical = 7.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(Icons.Refresh, null, tint = Color.White, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Reset", style = MaterialTheme.typography.labelMedium, color = Color.White)
                }
            }
        }

        Spacer(Modifier.height(16.dp))
        Row(Modifier.padding(horizontal = 24.dp), verticalAlignment = Alignment.Top) {
            Icon(Icons.Move, null, tint = c.inkMuted, modifier = Modifier.size(18.dp).padding(top = 1.dp))
            Spacer(Modifier.width(10.dp))
            Text(
                if (photo.maxZoom > 1f) {
                    "MediLens looks only inside the frame. Pinch to zoom and drag to move. For a skin spot, let it fill most of the frame."
                } else {
                    "MediLens looks only inside the frame. This image is small, so it can't be zoomed; drag to move it."
                },
                style = MaterialTheme.typography.bodyMedium, color = c.inkMuted,
            )
        }
        Spacer(Modifier.weight(1f))
        PrimaryButton(
            "Check this image",
            onClick = {
                haptics.confirm()
                onCheck(Framing(cx, cy, short / zoom))
            },
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp).padding(bottom = 16.dp).navigationBarsPadding(),
            icon = Icons.Scan,
            big = true,
            enabled = viewport > 0f,
        )
    }
}
