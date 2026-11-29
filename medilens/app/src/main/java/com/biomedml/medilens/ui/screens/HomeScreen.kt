package com.biomedml.medilens.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.biomedml.medilens.LocalApp
import com.biomedml.medilens.data.Category
import com.biomedml.medilens.data.Outcome
import com.biomedml.medilens.ui.Appear
import com.biomedml.medilens.ui.CheckImage
import com.biomedml.medilens.ui.IconBadge
import com.biomedml.medilens.ui.Icons
import com.biomedml.medilens.ui.LensCard
import com.biomedml.medilens.ui.LevelDot
import com.biomedml.medilens.ui.LocalHaptics
import com.biomedml.medilens.ui.Picker
import com.biomedml.medilens.ui.PrimaryButton
import com.biomedml.medilens.ui.SecondaryButton
import com.biomedml.medilens.ui.SectionTitle
import com.biomedml.medilens.ui.Wordmark
import com.biomedml.medilens.ui.icon
import com.biomedml.medilens.ui.theme.Lens

@Composable
fun HomeScreen(picker: Picker, onOpenHistory: () -> Unit, onOpenResult: (String) -> Unit) {
    val app = LocalApp.current
    val c = Lens.colors
    val checks by app.checks.collectAsStateWithLifecycle()

    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        Wordmark(Modifier.statusBarsPadding().padding(start = 20.dp, end = 20.dp, top = 16.dp))
        Spacer(Modifier.height(28.dp))

        Appear(0, animate = true) {
            Column(Modifier.padding(horizontal = 20.dp)) {
                Text("What would you like to check?", style = MaterialTheme.typography.headlineMedium, color = c.ink)
                Spacer(Modifier.height(6.dp))
                Text(
                    "A skin spot, a chest X-ray or a brain MRI scan. You'll get an answer in plain words in a few seconds.",
                    style = MaterialTheme.typography.bodyLarge, color = c.inkMuted,
                )
            }
        }
        Spacer(Modifier.height(20.dp))
        Appear(1, animate = true) {
            Column(Modifier.padding(horizontal = 20.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                PrimaryButton("Take a photo", picker.takePhoto, Modifier.fillMaxWidth(), icon = Icons.Camera, big = true)
                SecondaryButton("Choose from your photos", picker.choosePhoto, Modifier.fillMaxWidth(), icon = Icons.Image, big = true)
            }
        }

        if (checks.isNotEmpty()) {
            Spacer(Modifier.height(24.dp))
            Row(Modifier.fillMaxWidth().padding(end = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                SectionTitle("Recent checks", Modifier.weight(1f))
                val haptics = LocalHaptics.current
                TextButton(onClick = { haptics.tap(); onOpenHistory() }) {
                    Text("See all", color = c.brand, style = MaterialTheme.typography.labelLarge)
                }
            }
            LazyRow(contentPadding = PaddingValues(horizontal = 20.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                items(checks.take(6), key = { it.id }) { check ->
                    val outcome = Outcome.of(check)
                    LensCard(Modifier.width(148.dp), onClick = { onOpenResult(check.id) }, padding = 10.dp) {
                        CheckImage(check.id, Modifier.fillMaxWidth().aspectRatio(1f).clip(RoundedCornerShape(12.dp)))
                        Spacer(Modifier.height(10.dp))
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            if (outcome is Outcome.Result) {
                                LevelDot(outcome.level, 8.dp)
                                Spacer(Modifier.width(6.dp))
                            }
                            Text(
                                shortTitle(outcome), style = MaterialTheme.typography.labelLarge, color = c.ink,
                                maxLines = 1, overflow = TextOverflow.Ellipsis,
                            )
                        }
                        Text(
                            relativeTime(check.time), style = MaterialTheme.typography.bodySmall, color = c.inkMuted,
                            maxLines = 1,
                        )
                    }
                }
            }
        }

        Spacer(Modifier.height(24.dp))
        SectionTitle("What MediLens can check")
        Appear(2, animate = true) {
            LensCard(Modifier.padding(horizontal = 20.dp).fillMaxWidth(), padding = 0.dp) {
                KindRow(Category.SKIN.icon(), "Skin spots and moles", "Fill the frame with the spot, in good light and in focus.")
                HorizontalDivider(color = c.line, modifier = Modifier.padding(start = 66.dp))
                KindRow(Category.CHEST.icon(), "Chest X-rays", "The X-ray image file works best. A photo of it should be straight on.")
                HorizontalDivider(color = c.line, modifier = Modifier.padding(start = 66.dp))
                KindRow(Category.BRAIN.icon(), "Brain MRI scans", "One slice of the scan, as an image.")
            }
        }

        Spacer(Modifier.height(20.dp))
        Row(Modifier.padding(horizontal = 24.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.WifiOff, null, tint = c.inkFaint, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(8.dp))
            Text(
                "Works offline. Your images never leave this phone.",
                style = MaterialTheme.typography.bodySmall, color = c.inkFaint,
            )
        }
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
private fun KindRow(icon: ImageVector, title: String, body: String) {
    val c = Lens.colors
    Row(Modifier.fillMaxWidth().padding(16.dp), verticalAlignment = Alignment.Top) {
        Box(Modifier.padding(top = 2.dp)) { IconBadge(icon) }
        Spacer(Modifier.width(14.dp))
        Column {
            Text(title, style = MaterialTheme.typography.titleSmall, color = c.ink)
            Spacer(Modifier.height(2.dp))
            Text(body, style = MaterialTheme.typography.bodyMedium, color = c.inkMuted)
        }
    }
}

/** One line for a check in a list. */
fun shortTitle(outcome: Outcome): String = when (outcome) {
    is Outcome.Result -> outcome.finding.name
    is Outcome.NotSupported -> "Not something MediLens checks"
    is Outcome.AskType -> "Unknown kind of image"
}
