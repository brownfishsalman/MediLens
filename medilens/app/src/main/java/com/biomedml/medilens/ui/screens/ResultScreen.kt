package com.biomedml.medilens.ui.screens

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.biomedml.medilens.LocalApp
import com.biomedml.medilens.data.Category
import com.biomedml.medilens.data.Check
import com.biomedml.medilens.data.Confidence
import com.biomedml.medilens.data.Outcome
import com.biomedml.medilens.ui.Appear
import com.biomedml.medilens.ui.CategoryChip
import com.biomedml.medilens.ui.CheckImage
import com.biomedml.medilens.ui.ConfidenceMeter
import com.biomedml.medilens.ui.ConfirmDialog
import com.biomedml.medilens.ui.IconAction
import com.biomedml.medilens.ui.IconBadge
import com.biomedml.medilens.ui.Icons
import com.biomedml.medilens.ui.LensCard
import com.biomedml.medilens.ui.LevelPill
import com.biomedml.medilens.ui.LocalHaptics
import com.biomedml.medilens.ui.PickSheet
import com.biomedml.medilens.ui.Picker
import com.biomedml.medilens.ui.PrimaryButton
import com.biomedml.medilens.ui.SecondaryButton
import com.biomedml.medilens.ui.TopBar
import com.biomedml.medilens.ui.icon
import com.biomedml.medilens.ui.pressScale
import com.biomedml.medilens.ui.theme.Lens
import kotlinx.coroutines.delay

@Composable
fun ResultScreen(id: String, fresh: Boolean, picker: Picker, onBack: () -> Unit) {
    val app = LocalApp.current
    val c = Lens.colors
    val haptics = LocalHaptics.current
    val check by app.observe(id).collectAsStateWithLifecycle(initialValue = app.find(id))
    val saving by app.prefs.saveHistory.collectAsStateWithLifecycle()
    var pick by remember { mutableStateOf(false) }
    var confirmDelete by remember { mutableStateOf(false) }
    val ck = check

    Column(Modifier.fillMaxSize()) {
        TopBar(
            title = if (fresh) "Your result" else "Past check",
            subtitle = ck?.let { relativeTime(it.time) },
            onBack = onBack,
            actions = { if (!fresh && ck != null) IconAction(Icons.Trash, "Delete this check", { confirmDelete = true }, tint = c.inkMuted) },
        )
        if (ck == null) {
            Missing(onBack)
            return@Column
        }
        val outcome = remember(ck) { Outcome.of(ck) }

        // A result is felt as well as seen: when it first appears, and when it changes
        // after the person says what kind of image it is.
        val key = "${ck.task}:${ck.typeChosenByUser}"
        var felt by rememberSaveable { mutableStateOf<String?>(null) }
        LaunchedEffect(key) {
            if ((felt == null && fresh) || (felt != null && felt != key)) {
                delay(260)
                when (outcome) {
                    is Outcome.Result -> haptics.result(outcome.level)
                    is Outcome.NotSupported -> haptics.reject()
                    is Outcome.AskType -> haptics.result(null)
                }
            }
            felt = key
        }

        Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
            AnimatedContent(
                outcome,
                contentKey = { o -> o::class.simpleName + ((o as? Outcome.Result)?.category?.key ?: "") },
                transitionSpec = { fadeIn(tween(300, delayMillis = 80)) togetherWith fadeOut(tween(160)) },
                label = "outcome",
            ) { o ->
                Column(Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 20.dp)) {
                    when (o) {
                        is Outcome.Result -> ResultBody(ck, o, fresh)
                        is Outcome.NotSupported -> NotSupportedBody(ck, fresh)
                        is Outcome.AskType -> AskTypeBody(ck, fresh)
                    }
                }
            }
        }

        // Always within reach: the next check.
        Column(Modifier.fillMaxWidth().background(c.surface)) {
            HorizontalDivider(color = c.line)
            Column(Modifier.padding(horizontal = 20.dp, vertical = 12.dp).navigationBarsPadding()) {
                PrimaryButton("Check another image", { pick = true }, Modifier.fillMaxWidth(), icon = Icons.Camera, big = true)
                if (fresh) {
                    Spacer(Modifier.height(8.dp))
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center, verticalAlignment = Alignment.CenterVertically) {
                        Icon(if (saving) Icons.Lock else Icons.Info, null, tint = c.inkFaint, modifier = Modifier.size(14.dp))
                        Spacer(Modifier.width(6.dp))
                        Text(
                            if (saving) "Saved in History, only on this phone" else "Not saved: saving is off in Settings",
                            style = MaterialTheme.typography.bodySmall, color = c.inkFaint,
                        )
                    }
                }
            }
        }
    }

    if (pick) PickSheet(picker) { pick = false }
    if (confirmDelete) {
        ConfirmDialog(
            title = "Delete this check?",
            text = "The result and its image will be removed from this phone.",
            confirm = "Delete",
            onConfirm = {
                app.delete(id)
                app.finishDelete(id)
                onBack()
            },
            onDismiss = { confirmDelete = false },
        )
    }
}

@Composable
private fun ResultBody(check: Check, o: Outcome.Result, fresh: Boolean) {
    val app = LocalApp.current
    val c = Lens.colors
    val f = o.finding
    val (levelFg, levelBg) = c.level(o.level)

    Appear(0, fresh) { ImageHeader(check, o.category) }
    Spacer(Modifier.height(20.dp))
    Appear(1, fresh) { LevelPill(o.level) }
    Spacer(Modifier.height(14.dp))
    Appear(2, fresh) {
        Column {
            Text(f.headline, style = MaterialTheme.typography.headlineMedium, color = c.ink)
            Spacer(Modifier.height(8.dp))
            Text(f.explanation, style = MaterialTheme.typography.bodyLarge, color = c.inkMuted)
        }
    }
    Spacer(Modifier.height(16.dp))
    Appear(3, fresh) {
        Column {
            ConfidenceMeter(o.confidence, animate = fresh)
            if (o.alternative != null) {
                Spacer(Modifier.height(6.dp))
                Text(
                    "It could also be: ${o.alternative.name.lowercase()}.",
                    style = MaterialTheme.typography.bodyMedium, color = c.inkMuted,
                )
            }
        }
    }
    if (o.caution != null) {
        Spacer(Modifier.height(16.dp))
        Appear(4, fresh) {
            LensCard(Modifier.fillMaxWidth(), color = c.cautionSoft, border = c.cautionSoft) {
                Row(verticalAlignment = Alignment.Top) {
                    Icon(Icons.Triangle, null, tint = c.caution, modifier = Modifier.size(20.dp))
                    Spacer(Modifier.width(12.dp))
                    Text(o.caution, style = MaterialTheme.typography.bodyMedium, color = c.ink)
                }
            }
        }
    }
    Spacer(Modifier.height(16.dp))
    Appear(5, fresh) {
        LensCard(Modifier.fillMaxWidth()) {
            Row(verticalAlignment = Alignment.Top) {
                IconBadge(o.level.icon(), size = 40.dp, tint = levelFg, background = levelBg)
                Spacer(Modifier.width(14.dp))
                Column {
                    Text("What to do next", style = MaterialTheme.typography.titleMedium, color = c.ink)
                    Spacer(Modifier.height(4.dp))
                    Text(f.advice, style = MaterialTheme.typography.bodyLarge, color = c.ink)
                }
            }
        }
    }
    if ((o.typeUncertain || o.typeChosenByUser) && app.canChangeType(check.id)) {
        Spacer(Modifier.height(16.dp))
        Appear(6, fresh) {
            Column {
                Text(
                    if (o.typeChosenByUser) "You said this is ${o.category.labelLower}. Not right?"
                    else "MediLens isn't sure this is ${o.category.labelLower}. Is it something else?",
                    style = MaterialTheme.typography.bodyMedium, color = c.inkMuted,
                )
                Spacer(Modifier.height(10.dp))
                TypeChoices(check.id, exclude = o.category)
            }
        }
    }
    Spacer(Modifier.height(16.dp))
    Appear(7, fresh) { Details(check, o) }
    Spacer(Modifier.height(20.dp))
    Appear(8, fresh) { Disclaimer() }
}

@Composable
private fun ImageHeader(check: Check, category: Category?) {
    val c = Lens.colors
    Row(verticalAlignment = Alignment.CenterVertically) {
        CheckImage(check.id, Modifier.size(88.dp).clip(RoundedCornerShape(18.dp)).border(1.dp, c.line, RoundedCornerShape(18.dp)))
        Spacer(Modifier.width(16.dp))
        Column {
            if (category != null) CategoryChip(category)
            Spacer(Modifier.height(8.dp))
            Text(relativeTime(check.time), style = MaterialTheme.typography.bodySmall, color = c.inkMuted)
        }
    }
}

/** "Is it one of these?": run another specialist on the same image. */
@Composable
private fun TypeChoices(id: String, exclude: Category? = null) {
    val app = LocalApp.current
    val c = Lens.colors
    val haptics = LocalHaptics.current
    val rerunning by app.rerunning.collectAsStateWithLifecycle()
    var chosen by remember { mutableStateOf<Category?>(null) }
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Category.entries.filter { it != exclude }.forEach { cat ->
            val busy = rerunning == id && chosen == cat
            val interaction = remember { MutableInteractionSource() }
            Row(
                Modifier
                    .pressScale(interaction)
                    .clip(CircleShape)
                    .background(c.surface)
                    .border(1.dp, c.line, CircleShape)
                    .clickable(interaction, indication = androidx.compose.material3.ripple(), enabled = rerunning == null, role = Role.Button) {
                        haptics.tap()
                        chosen = cat
                        app.chooseType(id, cat)
                    }
                    .padding(start = 12.dp, end = 16.dp, top = 10.dp, bottom = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                if (busy) CircularProgressIndicator(Modifier.size(18.dp), color = c.brand, strokeWidth = 2.dp)
                else Icon(cat.icon(), null, tint = c.brand, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(8.dp))
                Text(cat.label, style = MaterialTheme.typography.labelLarge, color = c.ink)
            }
        }
    }
}

@Composable
private fun Details(check: Check, o: Outcome.Result) {
    val app = LocalApp.current
    val c = Lens.colors
    val haptics = LocalHaptics.current
    var open by rememberSaveable { mutableStateOf(false) }
    val turn by animateFloatAsState(if (open) 180f else 0f, spring(dampingRatio = 0.8f), label = "chevron")
    LensCard(Modifier.fillMaxWidth().animateContentSize(), padding = 0.dp) {
        Row(
            Modifier.fillMaxWidth().clickable(role = Role.Button) { haptics.tap(); open = !open }.padding(16.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text("More details", style = MaterialTheme.typography.titleSmall, color = c.ink, modifier = Modifier.weight(1f))
            Icon(Icons.ChevronDown, null, tint = c.inkMuted, modifier = Modifier.size(20.dp).rotate(turn))
        }
        AnimatedVisibility(open, enter = expandVertically() + fadeIn(), exit = shrinkVertically() + fadeOut()) {
            Column(Modifier.padding(start = 16.dp, end = 16.dp, bottom = 16.dp)) {
                Text("What MediLens considered", style = MaterialTheme.typography.labelMedium, color = c.inkMuted)
                Spacer(Modifier.height(10.dp))
                o.ranked.forEachIndexed { i, (finding, p) ->
                    ProbabilityBar(finding.name, p, top = i == 0, color = c.level(finding.level).first)
                    Spacer(Modifier.height(10.dp))
                }
                HorizontalDivider(color = c.line, modifier = Modifier.padding(vertical = 6.dp))
                val sens = app.sensitivity(o.category.key, o.finding.key)
                if (sens != null) {
                    Fact(
                        "When tested on images it had never seen, MediLens recognised " +
                            "${o.finding.name.lowercase()} in about ${(sens * 100).toInt()} of 100 cases.",
                    )
                }
                val typeP = o.router[o.category.key]
                Fact(
                    if (o.typeChosenByUser) "You chose the kind of image: ${o.category.labelLower}."
                    else "Kind of image: ${o.category.labelLower} (MediLens was ${percent(typeP ?: 0f)} sure).",
                )
                Fact("The percentages are calibrated: when MediLens says 80%, it was right about 8 times in 10 in testing.")
                if (o.confidence == Confidence.LOW) {
                    Fact("Low certainty usually means the image is unclear, unusual, or between two kinds of finding.")
                }
            }
        }
    }
}

@Composable
private fun ProbabilityBar(name: String, p: Float, top: Boolean, color: androidx.compose.ui.graphics.Color) {
    val c = Lens.colors
    var target by remember { mutableStateOf(0f) }
    LaunchedEffect(p) { target = p }
    val fill by animateFloatAsState(target, tween(600), label = "bar")
    Column {
        Row {
            Text(
                name, style = if (top) MaterialTheme.typography.titleSmall else MaterialTheme.typography.bodyMedium,
                color = if (top) c.ink else c.inkMuted, modifier = Modifier.weight(1f),
            )
            Text(percent(p), style = MaterialTheme.typography.bodyMedium, color = if (top) c.ink else c.inkMuted)
        }
        Spacer(Modifier.height(5.dp))
        Box(Modifier.fillMaxWidth().height(6.dp).clip(CircleShape).background(c.surface2)) {
            Box(Modifier.fillMaxWidth(fill.coerceIn(0.005f, 1f)).fillMaxHeight().clip(CircleShape).background(if (top) color else c.inkFaint))
        }
    }
}

@Composable
private fun Fact(text: String) {
    Text(text, style = MaterialTheme.typography.bodySmall, color = Lens.colors.inkMuted, modifier = Modifier.padding(vertical = 4.dp))
}

@Composable
private fun Disclaimer() {
    val c = Lens.colors
    Row(verticalAlignment = Alignment.Top) {
        Icon(Icons.Info, null, tint = c.inkFaint, modifier = Modifier.size(16.dp).padding(top = 1.dp))
        Spacer(Modifier.width(8.dp))
        Text(
            "MediLens is not a medical device and can be wrong. It does not replace a doctor. If you're worried, see one.",
            style = MaterialTheme.typography.bodySmall, color = c.inkFaint,
        )
    }
}

@Composable
private fun NotSupportedBody(check: Check, fresh: Boolean) {
    val app = LocalApp.current
    val c = Lens.colors
    Appear(0, fresh) { ImageHeader(check, null) }
    Spacer(Modifier.height(20.dp))
    Appear(1, fresh) {
        Column {
            Text("MediLens can't check this image", style = MaterialTheme.typography.headlineMedium, color = c.ink)
            Spacer(Modifier.height(8.dp))
            Text(
                "MediLens looks at close-up photos of skin spots, chest X-rays and brain MRI scans. This image doesn't look like any of those.",
                style = MaterialTheme.typography.bodyLarge, color = c.inkMuted,
            )
        }
    }
    if (app.canChangeType(check.id)) {
        Spacer(Modifier.height(20.dp))
        Appear(2, fresh) {
            Column {
                Text("Is it one of these after all?", style = MaterialTheme.typography.titleSmall, color = c.ink)
                Spacer(Modifier.height(10.dp))
                TypeChoices(check.id)
            }
        }
    }
    Spacer(Modifier.height(20.dp))
    Appear(3, fresh) { Tips() }
}

@Composable
private fun AskTypeBody(check: Check, fresh: Boolean) {
    val app = LocalApp.current
    val c = Lens.colors
    val haptics = LocalHaptics.current
    val rerunning by app.rerunning.collectAsStateWithLifecycle()
    val canChange = app.canChangeType(check.id)
    Appear(0, fresh) { ImageHeader(check, null) }
    Spacer(Modifier.height(20.dp))
    Appear(1, fresh) {
        Column {
            Text("What kind of image is this?", style = MaterialTheme.typography.headlineMedium, color = c.ink)
            Spacer(Modifier.height(8.dp))
            Text(
                if (canChange) "MediLens isn't sure what this image shows. Tell it, and it will look for signs."
                else "MediLens wasn't sure what this image showed. To get a result, check the image again.",
                style = MaterialTheme.typography.bodyLarge, color = c.inkMuted,
            )
        }
    }
    if (canChange) {
        Spacer(Modifier.height(20.dp))
        var chosen by remember { mutableStateOf<Category?>(null) }
        Category.entries.forEachIndexed { i, cat ->
            Appear(2 + i, fresh) {
                LensCard(
                    Modifier.fillMaxWidth().padding(bottom = 10.dp),
                    onClick = if (rerunning == null) ({ chosen = cat; app.chooseType(check.id, cat) }) else null,
                    padding = 14.dp,
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        IconBadge(cat.icon(), size = 40.dp)
                        Spacer(Modifier.width(14.dp))
                        Text(cat.label, style = MaterialTheme.typography.titleMedium, color = c.ink, modifier = Modifier.weight(1f))
                        if (rerunning == check.id && chosen == cat) {
                            CircularProgressIndicator(Modifier.size(20.dp), color = c.brand, strokeWidth = 2.dp)
                        } else {
                            Icon(Icons.ChevronRight, null, tint = c.inkFaint, modifier = Modifier.size(20.dp))
                        }
                    }
                }
            }
        }
    }
    Spacer(Modifier.height(10.dp))
    Appear(5, fresh) { Tips() }
}

@Composable
private fun Tips() {
    val c = Lens.colors
    LensCard(Modifier.fillMaxWidth()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Lightbulb, null, tint = c.brand, modifier = Modifier.size(20.dp))
            Spacer(Modifier.width(10.dp))
            Text("Tips for a good image", style = MaterialTheme.typography.titleSmall, color = c.ink)
        }
        Spacer(Modifier.height(8.dp))
        listOf(
            "Skin: close up, in daylight, in focus, with the spot filling most of the frame.",
            "X-ray or MRI: use the image file if you have it, or photograph the screen straight on, without glare.",
            "One spot or one scan slice per check.",
        ).forEach {
            Row(Modifier.padding(vertical = 3.dp)) {
                Text("•", color = c.inkMuted, modifier = Modifier.width(14.dp))
                Text(it, style = MaterialTheme.typography.bodyMedium, color = c.inkMuted)
            }
        }
    }
}

@Composable
private fun Missing(onBack: () -> Unit) {
    val c = Lens.colors
    Column(
        Modifier.fillMaxSize().padding(32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        Text("This check is no longer here", style = MaterialTheme.typography.titleLarge, color = c.ink, textAlign = TextAlign.Center)
        Spacer(Modifier.height(8.dp))
        Text(
            "It may have been deleted, or it wasn't saved because saving is off.",
            style = MaterialTheme.typography.bodyMedium, color = c.inkMuted, textAlign = TextAlign.Center,
        )
        Spacer(Modifier.height(20.dp))
        SecondaryButton("Back", onBack)
    }
}
