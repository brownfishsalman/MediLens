package com.biomedml.medilens.ui.screens

import androidx.compose.animation.animateColorAsState
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.biomedml.medilens.BuildConfig
import com.biomedml.medilens.LocalApp
import com.biomedml.medilens.data.Category
import com.biomedml.medilens.data.ThemeMode
import com.biomedml.medilens.ui.ConfirmDialog
import com.biomedml.medilens.ui.Haptics
import com.biomedml.medilens.ui.Icons
import com.biomedml.medilens.ui.LensCard
import com.biomedml.medilens.ui.LogoMark
import com.biomedml.medilens.ui.LocalHaptics
import com.biomedml.medilens.ui.LocalSnackbar
import com.biomedml.medilens.ui.NavRow
import com.biomedml.medilens.ui.PageTitle
import com.biomedml.medilens.ui.SectionTitle
import com.biomedml.medilens.ui.SwitchRow
import com.biomedml.medilens.ui.TopBar
import com.biomedml.medilens.ui.pressScale
import com.biomedml.medilens.ui.theme.Lens
import kotlinx.coroutines.launch

@Composable
fun SettingsScreen(onAbout: () -> Unit) {
    val app = LocalApp.current
    val c = Lens.colors
    val view = LocalView.current
    val snackbar = LocalSnackbar.current
    val scope = rememberCoroutineScope()
    val theme by app.prefs.theme.collectAsStateWithLifecycle()
    val vibration by app.prefs.haptics.collectAsStateWithLifecycle()
    val saving by app.prefs.saveHistory.collectAsStateWithLifecycle()
    val checks by app.checks.collectAsStateWithLifecycle()
    var confirmDeleteAll by remember { mutableStateOf(false) }

    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        PageTitle("Settings")
        SectionTitle("Appearance")
        LensCard(Modifier.padding(horizontal = 20.dp).fillMaxWidth(), padding = 6.dp) {
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                ThemeMode.entries.forEach { mode ->
                    ThemeOption(mode, selected = theme == mode, modifier = Modifier.weight(1f)) { app.prefs.setTheme(mode) }
                }
            }
        }
        SectionTitle("Feel", Modifier.padding(top = 12.dp))
        LensCard(Modifier.padding(horizontal = 20.dp).fillMaxWidth(), padding = 0.dp) {
            SwitchRow(
                Icons.Vibrate, "Vibration",
                "Gentle taps as you use MediLens, and a different pattern for each kind of result",
                vibration,
            ) { on ->
                app.prefs.setHaptics(on)
                // The old (switched-off) haptics can't confirm switching on; do it directly.
                if (on) Haptics(view, null, true).toggle(true)
            }
        }
        SectionTitle("History", Modifier.padding(top = 12.dp))
        LensCard(Modifier.padding(horizontal = 20.dp).fillMaxWidth(), padding = 0.dp) {
            SwitchRow(
                Icons.History, "Save checks on this phone",
                "Keep results so you can look back or compare a spot over time",
                saving,
            ) { app.prefs.setSaveHistory(it) }
            HorizontalDivider(color = c.line, modifier = Modifier.padding(start = 66.dp))
            NavRow(
                Icons.Trash, "Delete all checks",
                subtitle = if (checks.isEmpty()) "Nothing saved" else "${checks.size} saved on this phone",
                danger = true,
            ) { if (checks.isNotEmpty()) confirmDeleteAll = true }
        }
        SectionTitle("About", Modifier.padding(top = 12.dp))
        LensCard(Modifier.padding(horizontal = 20.dp).fillMaxWidth(), padding = 0.dp) {
            NavRow(Icons.Info, "How MediLens works", "Accuracy, privacy and what it learned from", onClick = onAbout)
        }
        Column(
            Modifier.fillMaxWidth().padding(vertical = 28.dp, horizontal = 32.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            LogoMark(32.dp)
            Spacer(Modifier.height(8.dp))
            Text("MediLens ${BuildConfig.VERSION_NAME}", style = MaterialTheme.typography.labelLarge, color = c.inkMuted)
            Spacer(Modifier.height(4.dp))
            Text(
                "Not a medical device. It can be wrong and does not replace a doctor.",
                style = MaterialTheme.typography.bodySmall, color = c.inkFaint, textAlign = TextAlign.Center,
            )
        }
    }

    if (confirmDeleteAll) {
        ConfirmDialog(
            title = "Delete all checks?",
            text = "All ${checks.size} saved results and their images will be removed from this phone. This can't be undone.",
            confirm = "Delete all",
            onConfirm = {
                app.deleteAll()
                scope.launch { snackbar.showSnackbar("All checks deleted") }
            },
            onDismiss = { confirmDeleteAll = false },
        )
    }
}

@Composable
private fun ThemeOption(mode: ThemeMode, selected: Boolean, modifier: Modifier, onClick: () -> Unit) {
    val c = Lens.colors
    val haptics = LocalHaptics.current
    val interaction = remember { MutableInteractionSource() }
    val bg by animateColorAsState(if (selected) c.brandSoft else c.surface, label = "themeBg")
    val fg by animateColorAsState(if (selected) c.brand else c.inkMuted, label = "themeFg")
    Column(
        modifier
            .pressScale(interaction)
            .clip(RoundedCornerShape(14.dp))
            .background(bg)
            .clickable(interaction, indication = null, role = Role.RadioButton) {
                if (!selected) haptics.tick()
                onClick()
            }
            .padding(vertical = 12.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Icon(
            when (mode) {
                ThemeMode.SYSTEM -> Icons.Smartphone
                ThemeMode.LIGHT -> Icons.Sun
                ThemeMode.DARK -> Icons.Moon
            },
            null, tint = fg, modifier = Modifier.size(22.dp),
        )
        Spacer(Modifier.height(6.dp))
        Text(mode.label, style = MaterialTheme.typography.labelLarge, color = fg)
    }
}

@Composable
fun AboutScreen(onBack: () -> Unit) {
    val app = LocalApp.current
    val c = Lens.colors
    Column(Modifier.fillMaxSize()) {
        TopBar("How MediLens works", onBack)
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(20.dp)) {
            Section(
                "What it does",
                "MediLens looks at a photo of a skin spot, a chest X-ray or a brain MRI scan and tells you, in plain words, " +
                    "what it sees and what to do next. It's a helper for understanding an image, not a diagnosis.",
            )
            Section(
                "How it works",
                "Four AI models run on your phone. The first recognises the kind of image. The second, chosen for that " +
                    "kind, looks for the signs it learned from tens of thousands of medical images from public research " +
                    "collections. MediLens looks only at the part of the image inside the frame.",
            )
            Text("How often it was right", style = MaterialTheme.typography.titleMedium, color = c.ink)
            Spacer(Modifier.height(4.dp))
            Text(
                "Measured on test images it had never seen before (not on phone photos, which can be harder).",
                style = MaterialTheme.typography.bodyMedium, color = c.inkMuted,
            )
            Spacer(Modifier.height(10.dp))
            LensCard(Modifier.fillMaxWidth(), padding = 0.dp) {
                val rows = listOf(
                    "Kind of image" to "router",
                    Category.SKIN.label + "s" to Category.SKIN.key,
                    Category.CHEST.label + "s" to Category.CHEST.key,
                    Category.BRAIN.label + " scans" to Category.BRAIN.key,
                )
                rows.forEachIndexed { i, (label, task) ->
                    if (i > 0) HorizontalDivider(color = c.line)
                    Row(Modifier.fillMaxWidth().padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text(label, style = MaterialTheme.typography.titleSmall, color = c.ink, modifier = Modifier.weight(1f))
                        val acc = app.testAccuracy(task)
                        Text(
                            when {
                                acc == null -> "–"
                                acc >= 0.995f -> "almost always"
                                else -> "about ${(acc * 100).toInt()} in 100"
                            },
                            style = MaterialTheme.typography.bodyMedium, color = c.inkMuted,
                        )
                    }
                }
            }
            Spacer(Modifier.height(24.dp))
            Section(
                "Your privacy",
                "Everything happens on this phone. MediLens has no internet permission at all, so it cannot send your " +
                    "images anywhere. Saved checks stay in MediLens's private storage, are left out of phone backups, " +
                    "and are deleted when you delete them or uninstall the app.",
            )
            Section(
                "Not a medical device",
                "MediLens can be wrong, in both directions: it can miss something, and it can worry you about something " +
                    "harmless. It doesn't know your history or symptoms. If something worries you, or a spot changes, " +
                    "see a doctor whatever MediLens says.",
            )
            Section(
                "What it learned from",
                "Skin: HAM10000, ISIC 2019 and 2020, PAD-UFES-20 and DermNet. Chest X-rays: the Kermany paediatric set " +
                    "and the RSNA Pneumonia Detection Challenge. Brain MRI: brain tumour sets from Kaggle and figshare. " +
                    "To recognise images it can't check: everyday photos (COCO), other X-rays, and other medical images (MedMNIST).",
            )
            Spacer(Modifier.height(8.dp).navigationBarsPadding())
        }
    }
}

@Composable
private fun Section(title: String, body: String) {
    val c = Lens.colors
    Text(title, style = MaterialTheme.typography.titleMedium, color = c.ink)
    Spacer(Modifier.height(4.dp))
    Text(body, style = MaterialTheme.typography.bodyLarge, color = c.inkMuted)
    Spacer(Modifier.height(24.dp))
}
