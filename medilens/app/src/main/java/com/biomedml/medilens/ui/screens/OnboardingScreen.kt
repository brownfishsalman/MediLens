package com.biomedml.medilens.ui.screens

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.background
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
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.biomedml.medilens.ui.IconBadge
import com.biomedml.medilens.ui.Icons
import com.biomedml.medilens.ui.LogoMark
import com.biomedml.medilens.ui.LocalHaptics
import com.biomedml.medilens.ui.PrimaryButton
import com.biomedml.medilens.ui.theme.Lens
import kotlinx.coroutines.launch
import kotlin.math.absoluteValue

private class Intro(val icon: ImageVector?, val title: String, val body: String)

private val PAGES = listOf(
    Intro(
        null, "Welcome to MediLens",
        "Take a photo of a skin spot, or use a chest X-ray or brain MRI image. MediLens tells you in plain words what it sees, and what to do next.",
    ),
    Intro(
        Icons.Lock, "Private by design",
        "Everything happens on your phone. MediLens has no internet access at all, so your images never leave it.",
    ),
    Intro(
        Icons.Stethoscope, "A helper, not a doctor",
        "MediLens can be wrong and can't diagnose anything. Always talk to a doctor about your health, especially if something worries you.",
    ),
)

@Composable
fun OnboardingScreen(onDone: () -> Unit) {
    val c = Lens.colors
    val haptics = LocalHaptics.current
    val pager = rememberPagerState { PAGES.size }
    val scope = rememberCoroutineScope()
    val last = pager.currentPage == PAGES.lastIndex

    LaunchedEffect(pager) {
        var first = true
        androidx.compose.runtime.snapshotFlow { pager.settledPage }.collect {
            if (!first) haptics.tick()
            first = false
        }
    }

    Column(Modifier.fillMaxSize().background(c.canvas).statusBarsPadding().navigationBarsPadding()) {
        Row(Modifier.fillMaxWidth().height(56.dp).padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Spacer(Modifier.weight(1f))
            if (!last) {
                TextButton(onClick = {
                    haptics.tap()
                    scope.launch { pager.animateScrollToPage(PAGES.lastIndex) }
                }) { Text("Skip", color = c.inkMuted, style = MaterialTheme.typography.labelLarge) }
            }
        }
        HorizontalPager(pager, Modifier.weight(1f)) { page ->
            val p = PAGES[page]
            // Content drifts and fades with the swipe.
            val offset = (pager.currentPage - page) + pager.currentPageOffsetFraction
            Column(
                Modifier
                    .fillMaxSize()
                    .graphicsLayer {
                        alpha = 1f - offset.absoluteValue.coerceIn(0f, 1f) * 0.7f
                        translationX = offset * size.width * 0.25f
                    }
                    .padding(horizontal = 32.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.Center,
            ) {
                if (p.icon == null) LogoMark(132.dp, animated = true) else IconBadge(p.icon, size = 112.dp)
                Spacer(Modifier.height(36.dp))
                Text(p.title, style = MaterialTheme.typography.headlineMedium, color = c.ink, textAlign = TextAlign.Center)
                Spacer(Modifier.height(14.dp))
                Text(p.body, style = MaterialTheme.typography.bodyLarge, color = c.inkMuted, textAlign = TextAlign.Center)
            }
        }
        Row(Modifier.fillMaxWidth().padding(vertical = 20.dp), horizontalArrangement = Arrangement.Center) {
            repeat(PAGES.size) { i ->
                val active = i == pager.currentPage
                val w by animateDpAsState(if (active) 24.dp else 8.dp, spring(dampingRatio = 0.7f), label = "dot")
                val color by animateColorAsState(if (active) c.brand else c.line, label = "dotColor")
                Box(Modifier.padding(horizontal = 4.dp).height(8.dp).width(w).clip(CircleShape).background(color))
            }
        }
        PrimaryButton(
            text = if (last) "I understand, let's start" else "Next",
            onClick = {
                if (last) {
                    haptics.confirm()
                    onDone()
                } else scope.launch { pager.animateScrollToPage(pager.currentPage + 1) }
            },
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp).padding(bottom = 16.dp),
            big = true,
        )
    }
}
