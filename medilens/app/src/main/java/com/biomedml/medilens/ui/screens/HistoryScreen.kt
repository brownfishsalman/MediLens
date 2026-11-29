package com.biomedml.medilens.ui.screens

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarResult
import androidx.compose.material3.SwipeToDismissBox
import androidx.compose.material3.SwipeToDismissBoxValue
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberSwipeToDismissBoxState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.biomedml.medilens.LocalApp
import com.biomedml.medilens.data.Category
import com.biomedml.medilens.data.Check
import com.biomedml.medilens.data.Outcome
import com.biomedml.medilens.ui.CheckImage
import com.biomedml.medilens.ui.Icons
import com.biomedml.medilens.ui.LensCard
import com.biomedml.medilens.ui.LogoMark
import com.biomedml.medilens.ui.LevelDot
import com.biomedml.medilens.ui.LocalHaptics
import com.biomedml.medilens.ui.LocalSnackbar
import com.biomedml.medilens.ui.PageTitle
import com.biomedml.medilens.ui.PickSheet
import com.biomedml.medilens.ui.Picker
import com.biomedml.medilens.ui.PrimaryButton
import com.biomedml.medilens.ui.SectionTitle
import com.biomedml.medilens.ui.theme.Lens
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.launch

@Composable
fun HistoryScreen(picker: Picker, onOpen: (String) -> Unit, onSettings: () -> Unit) {
    val app = LocalApp.current
    val c = Lens.colors
    val haptics = LocalHaptics.current
    val snackbar = LocalSnackbar.current
    val scope = rememberCoroutineScope()
    val checks by app.checks.collectAsStateWithLifecycle()
    val loaded by app.historyLoaded.collectAsStateWithLifecycle()
    val saving by app.prefs.saveHistory.collectAsStateWithLifecycle()
    var pick by remember { mutableStateOf(false) }

    fun delete(check: Check) {
        app.delete(check.id)
        scope.launch {
            snackbar.currentSnackbarData?.dismiss()
            val r = snackbar.showSnackbar("Check deleted", actionLabel = "Undo", duration = SnackbarDuration.Short)
            if (r == SnackbarResult.ActionPerformed) {
                haptics.tap()
                app.undoDelete(check.id)
            } else app.finishDelete(check.id)
        }
    }

    Column(Modifier.fillMaxSize()) {
        PageTitle("History", "Saved only on this phone")
        if (!loaded) return@Column
        if (checks.isEmpty()) {
            Empty(saving, onCheck = { pick = true }, onSettings = onSettings)
        } else {
            val days = remember(checks) { checks.groupBy { dayLabel(it.time) }.toList() }
            LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 24.dp)) {
                days.forEach { (day, list) ->
                    item(key = "day-$day") { SectionTitle(day, Modifier.animateItem()) }
                    items(list, key = { it.id }) { check ->
                        SwipeRow(check, onOpen = { onOpen(check.id) }, onDelete = { delete(check) }, modifier = Modifier.animateItem())
                    }
                }
                item(key = "hint") {
                    Text(
                        "Swipe a check to the left to delete it.",
                        style = MaterialTheme.typography.bodySmall, color = c.inkFaint, textAlign = TextAlign.Center,
                        modifier = Modifier.fillMaxWidth().padding(top = 12.dp).animateItem(),
                    )
                }
            }
        }
    }
    if (pick) PickSheet(picker) { pick = false }
}

@Composable
private fun SwipeRow(check: Check, onOpen: () -> Unit, onDelete: () -> Unit, modifier: Modifier = Modifier) {
    val c = Lens.colors
    val haptics = LocalHaptics.current
    val state = rememberSwipeToDismissBoxState(positionalThreshold = { it * 0.4f })
    // A tick when the swipe passes the point where letting go deletes (and when it goes back).
    LaunchedEffect(state) {
        snapshotFlow { state.targetValue }.drop(1).collect { haptics.threshold() }
    }
    LaunchedEffect(state.currentValue) {
        if (state.currentValue == SwipeToDismissBoxValue.EndToStart) onDelete()
    }
    val outcome = remember(check) { Outcome.of(check) }
    SwipeToDismissBox(
        state = state,
        enableDismissFromStartToEnd = false,
        modifier = modifier.padding(horizontal = 20.dp, vertical = 5.dp),
        backgroundContent = {
            val armed = state.targetValue == SwipeToDismissBoxValue.EndToStart
            val iconScale by animateFloatAsState(if (armed) 1.2f else 0.9f, label = "trash")
            Box(
                Modifier.fillMaxSize().clip(RoundedCornerShape(20.dp)).background(c.dangerSoft).padding(end = 24.dp),
                contentAlignment = Alignment.CenterEnd,
            ) {
                Icon(Icons.Trash, "Delete", tint = c.danger, modifier = Modifier.size(24.dp).scale(iconScale))
            }
        },
    ) {
        LensCard(Modifier.fillMaxWidth(), onClick = onOpen, padding = 12.dp) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                CheckImage(check.id, Modifier.size(58.dp).clip(RoundedCornerShape(14.dp)))
                Spacer(Modifier.width(14.dp))
                Column(Modifier.weight(1f)) {
                    Text(shortTitle(outcome), style = MaterialTheme.typography.titleSmall, color = c.ink, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Spacer(Modifier.height(2.dp))
                    val kind = Category.of(check.task)?.label ?: "Image"
                    Text("$kind · ${timeOfDay(check.time)}", style = MaterialTheme.typography.bodySmall, color = c.inkMuted, maxLines = 1)
                }
                Spacer(Modifier.width(8.dp))
                if (outcome is Outcome.Result) LevelDot(outcome.level)
                Icon(Icons.ChevronRight, null, tint = c.inkFaint, modifier = Modifier.padding(start = 6.dp).size(20.dp))
            }
        }
    }
}

@Composable
private fun Empty(saving: Boolean, onCheck: () -> Unit, onSettings: () -> Unit) {
    val c = Lens.colors
    val haptics = LocalHaptics.current
    Column(
        Modifier.fillMaxSize().padding(32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        LogoMark(84.dp)
        Spacer(Modifier.height(20.dp))
        Text("No checks yet", style = MaterialTheme.typography.titleLarge, color = c.ink)
        Spacer(Modifier.height(6.dp))
        Text(
            if (saving) "Your checks will appear here, so you can look back or compare a spot over time. They stay on this phone."
            else "Saving checks is off, so nothing is kept after you leave a result.",
            style = MaterialTheme.typography.bodyMedium, color = c.inkMuted, textAlign = TextAlign.Center,
        )
        Spacer(Modifier.height(20.dp))
        if (saving) {
            PrimaryButton("Check an image", onCheck, icon = Icons.Camera)
        } else {
            TextButton(onClick = { haptics.tap(); onSettings() }) { Text("Turn saving on in Settings", color = c.brand) }
        }
    }
}
