package com.biomedml.medilens.ui.screens

import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.biomedml.medilens.LocalApp
import com.biomedml.medilens.Stage
import com.biomedml.medilens.ui.IconBadge
import com.biomedml.medilens.ui.Icons
import com.biomedml.medilens.ui.LogoMark
import com.biomedml.medilens.ui.LocalHaptics
import com.biomedml.medilens.ui.Picker
import com.biomedml.medilens.ui.PrimaryButton
import com.biomedml.medilens.ui.SecondaryButton
import com.biomedml.medilens.ui.theme.Lens

private val STEPS = listOf("Preparing the image", "Recognising the kind of image", "Looking for signs")

@Composable
fun AnalyzingScreen(onCancel: () -> Unit, picker: Picker) {
    val app = LocalApp.current
    val c = Lens.colors
    val haptics = LocalHaptics.current
    val stage by app.stage.collectAsStateWithLifecycle()
    // Keep the last progress on screen while the result slides in.
    var shown by remember { mutableStateOf(stage as? Stage.Analyzing) }
    LaunchedEffect(stage) { (stage as? Stage.Analyzing)?.let { shown = it } }
    val a = shown
    BackHandler { onCancel() }
    LaunchedEffect(a?.step) { if (a != null && a.step > 0) haptics.tick() }

    val failed = stage as? Stage.Failed
    if (failed != null) {
        LaunchedEffect(Unit) { haptics.reject() }
        Column(
            Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().padding(32.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
        ) {
            IconBadge(Icons.Triangle, size = 64.dp, tint = c.danger, background = c.dangerSoft)
            Spacer(Modifier.height(16.dp))
            Text(failed.message, style = MaterialTheme.typography.bodyLarge, color = c.inkMuted, textAlign = TextAlign.Center)
            Spacer(Modifier.height(24.dp))
            PrimaryButton("Take a photo", picker.takePhoto, Modifier.fillMaxWidth(), icon = Icons.Camera)
            Spacer(Modifier.height(10.dp))
            SecondaryButton("Choose from your photos", picker.choosePhoto, Modifier.fillMaxWidth(), icon = Icons.Image)
            Spacer(Modifier.height(4.dp))
            TextButton(onClick = { haptics.tap(); onCancel() }) { Text("Back", color = c.inkMuted) }
        }
        return
    }

    Column(
        Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().padding(horizontal = 32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Spacer(Modifier.weight(0.8f))
        Box(
            Modifier
                .size(228.dp)
                .clip(RoundedCornerShape(28.dp))
                .background(c.surface2)
                .border(1.dp, c.line, RoundedCornerShape(28.dp))
                .scanSweep(c.waveA),
            contentAlignment = Alignment.Center,
        ) {
            val image = a?.image
            if (image != null) Image(image, null, contentScale = ContentScale.Crop, modifier = Modifier.matchParentSize())
            else LogoMark(72.dp, animated = true)
        }
        Spacer(Modifier.height(32.dp))
        Text("Looking at your image", style = MaterialTheme.typography.headlineSmall, color = c.ink)
        Spacer(Modifier.height(20.dp))
        Column(Modifier.widthIn(max = 320.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            STEPS.forEachIndexed { i, label ->
                val step = a?.step ?: 0
                val state = when {
                    i == 2 && a?.skipsSigns == true -> StepState.SKIPPED
                    step > i -> StepState.DONE
                    step == i -> StepState.ACTIVE
                    else -> StepState.PENDING
                }
                StepRow(label, state)
            }
        }
        Spacer(Modifier.weight(1f))
        TextButton(onClick = { haptics.tap(); onCancel() }, modifier = Modifier.padding(bottom = 12.dp)) {
            Text("Cancel", color = c.inkMuted, style = MaterialTheme.typography.labelLarge)
        }
    }
}

private enum class StepState { PENDING, ACTIVE, DONE, SKIPPED }

@Composable
private fun StepRow(label: String, state: StepState) {
    val c = Lens.colors
    val textColor by animateColorAsState(
        when (state) {
            StepState.ACTIVE, StepState.DONE -> c.ink
            else -> c.inkFaint
        },
        tween(250), label = "step",
    )
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(26.dp), contentAlignment = Alignment.Center) {
            AnimatedContent(
                state,
                transitionSpec = { (fadeIn(tween(180)) + scaleIn(spring(dampingRatio = 0.5f), initialScale = 0.4f)) togetherWith fadeOut(tween(120)) },
                label = "stepIcon",
            ) { s ->
                when (s) {
                    StepState.DONE -> Box(Modifier.size(24.dp).clip(CircleShape).background(c.brand), contentAlignment = Alignment.Center) {
                        Icon(Icons.Check, null, tint = c.brandInk, modifier = Modifier.size(15.dp))
                    }
                    StepState.ACTIVE -> CircularProgressIndicator(color = c.brand, strokeWidth = 2.5.dp, modifier = Modifier.size(22.dp))
                    StepState.SKIPPED -> Box(Modifier.size(24.dp).clip(CircleShape).background(c.surface2), contentAlignment = Alignment.Center) {
                        Box(Modifier.width(10.dp).height(2.dp).background(c.inkFaint))
                    }
                    StepState.PENDING -> Box(Modifier.size(22.dp).border(2.dp, c.line, CircleShape))
                }
            }
        }
        Spacer(Modifier.width(14.dp))
        Text(
            if (state == StepState.SKIPPED) "$label (not needed)" else label,
            style = MaterialTheme.typography.titleSmall,
            color = textColor,
        )
    }
}

/** A soft band of light that sweeps over the image while MediLens works. */
@Composable
private fun Modifier.scanSweep(color: Color): Modifier {
    val t = rememberInfiniteTransition(label = "sweep")
    val y by t.animateFloat(-0.35f, 1.35f, infiniteRepeatable(tween(1700, easing = LinearEasing), RepeatMode.Reverse), label = "y")
    return drawWithContent {
        drawContent()
        val band = size.height * 0.32f
        val top = y * size.height - band / 2f
        drawRect(
            Brush.verticalGradient(
                listOf(Color.Transparent, color.copy(alpha = 0.38f), Color.Transparent),
                startY = top, endY = top + band,
            ),
            topLeft = Offset(0f, top), size = Size(size.width, band),
        )
        drawRect(color.copy(alpha = 0.7f), topLeft = Offset(0f, y * size.height - 1f), size = Size(size.width, 2f))
    }
}
