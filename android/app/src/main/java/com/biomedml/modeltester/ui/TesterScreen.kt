package com.biomedml.modeltester.ui

import android.content.ActivityNotFoundException
import android.content.Context
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.biomedml.modeltester.Analysis
import com.biomedml.modeltester.BenchmarkRow
import com.biomedml.modeltester.BuildConfig
import com.biomedml.modeltester.Comparison
import com.biomedml.modeltester.PreparedInput
import com.biomedml.modeltester.TesterViewModel
import com.biomedml.modeltester.UiState
import com.biomedml.modeltester.ml.CONFIDENT
import com.biomedml.modeltester.ml.ClassScore
import com.biomedml.modeltester.ml.Engine
import com.biomedml.modeltester.ml.ModelResult
import com.biomedml.modeltester.ml.ModelVersion
import com.biomedml.modeltester.ml.Task
import com.biomedml.modeltester.ml.isUncertain
import java.io.File
import java.util.Locale

/**
 * Probability as a percentage, rounded down so it agrees with the 80% "uncertain" rule
 * (79.96% shows as 79.9%); never shows a misleading "100.0%" or "0.0%".
 */
private fun pct(p: Float) = when {
    p >= 0.999f -> "> 99.9%"
    p < 0.001f -> "< 0.1%"
    else -> String.format(Locale.US, "%.1f%%", Math.floor(p * 1000.0) / 10.0)
}

private fun ms(v: Double) = String.format(Locale.US, "%.1f ms", v)

/** What a specialist was trained on, for warnings. */
private fun kind(t: Task) = when (t) {
    Task.SKIN -> "skin lesion photos"
    Task.CHEST -> "chest X-rays"
    Task.BRAIN -> "brain MRI scans"
    Task.ROUTER -> "images"
}

@Composable
fun TesterScreen(vm: TesterViewModel) {
    val state by vm.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val idle = state.busy == null

    // Keep the screen on during the speed test: once the screen turns off, Android
    // moves the app to the slow background cores and the timings become meaningless.
    val view = LocalView.current
    val timing = state.progress != null
    DisposableEffect(timing) {
        view.keepScreenOn = timing
        onDispose { view.keepScreenOn = false }
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) vm.onImageChosen(uri)
    }
    var cameraUri by rememberSaveable { mutableStateOf<Uri?>(null) }
    val camera = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { saved ->
        val uri = cameraUri
        if (saved && uri != null) vm.onImageChosen(uri)
    }

    Scaffold(
        topBar = {
            TopAppBar(title = {
                Column {
                    Text("Model Tester")
                    Text("Research models on this phone. Not a diagnosis.",
                        style = MaterialTheme.typography.labelMedium)
                }
            })
        },
    ) { padding ->
        Column(
            Modifier
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Disclaimer()

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(
                    enabled = idle,
                    onClick = {
                        picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                    },
                ) { Text("Choose photo") }
                OutlinedButton(enabled = idle, onClick = {
                    val uri = newCameraUri(context)
                    cameraUri = uri
                    try {
                        camera.launch(uri)
                    } catch (e: ActivityNotFoundException) {
                        vm.showError("No camera app found on this phone. Use “Choose photo” instead.")
                    }
                }) { Text("Take photo") }
            }

            state.busy?.let { Busy(it, state.progress) }
            state.error?.let { ErrorCard(it, vm::dismissError) }

            val input = state.input
            if (input == null && idle) {
                Text(
                    "Pick a skin lesion photo, a chest X-ray or a brain MRI, or share an image from the " +
                        "gallery to “Model Tester”. Photos of a screen are accepted, but the models were " +
                        "only tested on original scans, so expect lower accuracy; check the " +
                        "“What the models see” crop.",
                    style = MaterialTheme.typography.bodyMedium,
                )
            }
            input?.let { InputCard(it.of(state.version)) }
            state.analysis?.let { AnalysisCards(it) }

            if (input != null) {
                OutlinedButton(onClick = vm::compare, enabled = idle) {
                    Text("Compare v2 and v1 on this image")
                }
            }
            state.comparison?.let { ComparisonCard(it) }

            Settings(state, vm, idle)

            HorizontalDivider()
            OutlinedButton(onClick = vm::runBenchmark, enabled = idle) {
                Text("Run speed test (about 5 minutes)")
            }
            state.benchmark?.let { BenchmarkCard(it, state.benchmarkEngine ?: Engine.CPU) }

            Text(
                "ONNX Runtime ${BuildConfig.ORT_VERSION} · ${vm.runThreads} threads · " +
                    "app ${BuildConfig.VERSION_NAME} · offline, no data leaves the phone",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(24.dp))
        }
    }
}

/** A fresh file in cache/camera for the camera app to write; older shots are deleted. */
private fun newCameraUri(context: Context): Uri {
    val dir = File(context.cacheDir, "camera").apply { mkdirs() }
    dir.listFiles()?.forEach { it.delete() }
    val file = File(dir, "photo_${System.currentTimeMillis()}.jpg")
    return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
}

@Composable
private fun Disclaimer() {
    Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.tertiaryContainer)) {
        Text(
            "Research prototype for testing the models. Not a medical device: never use it " +
                "to diagnose or to decide on treatment. See a doctor about any health concern.",
            Modifier.padding(12.dp),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onTertiaryContainer,
        )
    }
}

@Composable
private fun Busy(message: String, progress: Float?) {
    if (progress != null) {
        // A still bar, not a spinner: an animation would compete with the timed runs.
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            LinearProgressIndicator(progress = { progress }, modifier = Modifier.fillMaxWidth())
            Text(message, style = MaterialTheme.typography.bodySmall)
        }
    } else {
        Row(verticalAlignment = Alignment.CenterVertically) {
            CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
            Spacer(Modifier.width(12.dp))
            Text(message, style = MaterialTheme.typography.bodyMedium)
        }
    }
}

@Composable
private fun ErrorCard(message: String, onDismiss: () -> Unit) {
    Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer)) {
        Column(Modifier.padding(12.dp)) {
            Text(message, color = MaterialTheme.colorScheme.onErrorContainer)
            TextButton(onClick = onDismiss) { Text("OK") }
        }
    }
}

@Composable
private fun Settings(state: UiState, vm: TesterViewModel, enabled: Boolean) {
    Card {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Settings", style = MaterialTheme.typography.titleSmall)
            Label("Models")
            Segmented(ModelVersion.entries, state.version, { it.label }, vm::setVersion, enabled)
            Note(if (state.version == ModelVersion.V2)
                "v2: the rebuilt models (larger, 384 px, trained on more data, full precision)."
            else
                "v1: the first, small int8 models, kept for comparison.")
            Label("Engine")
            Segmented(Engine.entries, state.engine, { it.label }, vm::setEngine, enabled)
            if (state.engine == Engine.XNNPACK) {
                Note("XNNPACK runs the convolution layers; the other layers run on one CPU thread. " +
                    "Its results have not been checked against the PC results.")
            }
            Label("Specialist")
            val options = listOf<Task?>(null) + Task.SPECIALISTS
            Segmented(options, state.specialistOverride, { shortName(it) }, vm::setSpecialistOverride, enabled)
            state.specialistOverride?.let {
                Note("Fixed to the ${it.title} model for every photo, whatever the router says. " +
                    "Pick Auto to follow the router again.", warning = true)
            }
        }
    }
}

private fun shortName(t: Task?) = when (t) {
    null -> "Auto"
    Task.SKIN -> "Skin"
    Task.CHEST -> "X-ray"
    Task.BRAIN -> "MRI"
    Task.ROUTER -> "Router"
}

@Composable
private fun Label(text: String) =
    Text(text, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)

@Composable
private fun Note(text: String, warning: Boolean = false) = Text(
    text,
    style = MaterialTheme.typography.bodySmall,
    color = if (warning) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant,
)

@Composable
private fun <T> Segmented(options: List<T>, selected: T, label: (T) -> String, onSelect: (T) -> Unit, enabled: Boolean) {
    SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
        options.forEachIndexed { i, option ->
            SegmentedButton(
                selected = option == selected,
                onClick = { if (option != selected) onSelect(option) },
                enabled = enabled,
                shape = SegmentedButtonDefaults.itemShape(i, options.size),
                icon = {}, // no check mark, so four short labels fit on a narrow phone
            ) { Text(label(option), maxLines = 1) }
        }
    }
}

@Composable
private fun InputCard(input: PreparedInput) {
    Card {
        Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
            Image(
                bitmap = input.preview.asImageBitmap(),
                contentDescription = "The square crop the models see",
                modifier = Modifier.size(112.dp),
                filterQuality = FilterQuality.None,
            )
            Spacer(Modifier.width(12.dp))
            Column {
                Text("What the models see", style = MaterialTheme.typography.titleSmall)
                Text(input.description, style = MaterialTheme.typography.bodySmall)
                Text("Preparing the image: ${ms(input.prepMillis)}", style = MaterialTheme.typography.labelSmall)
            }
        }
    }
}

@Composable
private fun AnalysisCards(a: Analysis) {
    val router = a.router
    ResultCard(
        title = "Image type (router)",
        r = router,
        notes = listOf((if (router.version == ModelVersion.V2)
            "The router learned skin photos, chest X-rays and brain MRIs, and to put everyday photos " +
                "and other medical images it saw (other X-rays, CT, ultrasound, eye photos, blood " +
                "smears) under “other”. Kinds of image it never saw may still get a wrong label."
        else
            "The v1 router only learned to tell skin photos, chest X-rays and brain MRIs from " +
                "everyday photos. Other medical images (CT, other X-rays, ultrasound, rashes) still " +
                "get one of these labels.") to false),
    )
    val spec = a.specialist
    if (spec == null) {
        Card {
            Text(
                "The router puts this image in “${router.top.name}”, so no specialist ran. " +
                    "To run one anyway, pick it under Settings → Specialist (its answer will " +
                    "only mean something if the image really is that kind of scan).",
                Modifier.padding(12.dp),
                style = MaterialTheme.typography.bodyMedium,
            )
        }
        return
    }
    val notes = ArrayList<Pair<String, Boolean>>()
    val routed = Task.forRouterClass(router.top.key)
    val routerSure = !isUncertain(router.scores)
    if (routed != spec.task && routerSure) {
        notes += ("The router thinks this is “${router.top.name}” (${pct(router.top.probability)}). " +
            "The ${spec.task.title} model only learned from ${kind(spec.task)}, so its answer below " +
            "means nothing for this picture.") to true
    } else if (routed != spec.task) {
        notes += ("The router leans towards “${router.top.name}” (${pct(router.top.probability)}) " +
            "but is not sure. If this is not one of the ${kind(spec.task)}, the answer below " +
            "means nothing.") to true
    } else if (!routerSure) {
        notes += ("The router is not sure this is one of the ${kind(spec.task)} " +
            "(${pct(router.top.probability)}). If it is not, the answer below means nothing.") to true
    }
    notes += "Research model output, not a diagnosis." to false
    a.specialistInfo?.testSensitivity?.get(spec.top.key)?.let { sens ->
        notes += ("On its test set, this ${spec.version.key} model named ${spec.top.name} for " +
            "${pct(sens)} of the ${spec.top.name} images.") to false
    }
    ResultCard(
        title = "${spec.task.title} model (${if (a.forcedByUser) "chosen by you" else "chosen by the router"})",
        r = spec,
        notes = notes,
    )
}

@Composable
private fun ResultCard(title: String, r: ModelResult, notes: List<Pair<String, Boolean>> = emptyList()) {
    Card {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(title, style = MaterialTheme.typography.titleSmall)
            for ((text, warning) in notes.filter { it.second }) Note(text, warning = true)
            Label("Model's top class")
            Text(r.top.name, style = MaterialTheme.typography.titleLarge)
            Text("score ${pct(r.top.probability)}", style = MaterialTheme.typography.bodyMedium)
            if (isUncertain(r.scores)) {
                Note("Uncertain: no class reaches ${(CONFIDENT * 100).toInt()}%. Treat this as a guess.",
                    warning = true)
            }
            for (s in r.scores.sortedByDescending { it.probability }) ScoreRow(s, s == r.top)
            for ((text, _) in notes.filterNot { it.second }) Note(text)
            val runs = if (r.views > 1) " for ${r.views} runs (image + flipped copies, averaged)" else ""
            Text("${r.version.label} · ${r.engine.label} engine · ${ms(r.millis)}$runs",
                style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun ScoreRow(s: ClassScore, top: Boolean) {
    Column {
        Row(Modifier.fillMaxWidth()) {
            Text(s.name, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium,
                fontWeight = if (top) FontWeight.SemiBold else FontWeight.Normal)
            Text(pct(s.probability), style = MaterialTheme.typography.bodyMedium)
        }
        LinearProgressIndicator(
            progress = { s.probability },
            modifier = Modifier.fillMaxWidth().height(6.dp),
            drawStopIndicator = {},
        )
    }
}

@Composable
private fun ComparisonCard(c: Comparison) {
    Card {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("v2 vs v1 on this image (${c.engine.label} engine)", style = MaterialTheme.typography.titleSmall)
            for ((n, o) in c.v2.zip(c.v1)) {
                val same = n.top.key == o.top.key
                Text("${n.task.title}: " + if (same) "same top class (${n.top.name})" else
                    "DIFFERENT top class: v2 ${n.top.name}, v1 ${o.top.name}",
                    style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold,
                    color = if (same) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.error)
                TableRow("Class", "v2", "v1", header = true)
                // By class key: the v2 chest model has a class v1 lacks ("other abnormality").
                val old = o.scores.associateBy { it.key }
                for (s in n.scores) {
                    TableRow(s.name, pct(s.probability), old[s.key]?.let { pct(it.probability) } ?: "not in v1")
                }
                TableRow("Time (warm)", ms(n.millis), ms(o.millis))
            }
            Note("v2 times include its test-time augmentation runs. For reliable timings use the speed test.")
        }
    }
}

@Composable
private fun BenchmarkCard(rows: List<BenchmarkRow>, engine: Engine) {
    Card {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text("Speed on this phone (${engine.label} engine)", style = MaterialTheme.typography.titleSmall)
            Note("Milliseconds for one model run: median of 10-50 runs (about 8 s) after at least 1 s " +
                "of warm-up, the faster of two passes; 90th percentile in brackets. A v2 answer with " +
                "test-time augmentation costs 2-4 runs.")
            TableRow("Model", "1 thread", "4 threads", header = true)
            for (task in Task.entries) {
                for (v in ModelVersion.entries) {
                    val one = rows.firstOrNull { it.task == task && it.version == v && it.threads == 1 }
                    val four = rows.firstOrNull { it.task == task && it.version == v && it.threads == 4 }
                    fun cell(r: BenchmarkRow?) =
                        r?.let { String.format(Locale.US, "%.1f (%.1f)", it.medianMs, it.p90Ms) } ?: "-"
                    TableRow("${task.title} ${v.key}", cell(one), cell(four))
                }
            }
            if (engine == Engine.XNNPACK) {
                Note("XNNPACK: the layers it does not support ran on one CPU thread in both columns.")
            }
            Note("Phones slow down when hot or in battery saver; run the test twice to check.")
        }
    }
}

@Composable
private fun TableRow(a: String, b: String, c: String, header: Boolean = false) {
    val style = if (header) MaterialTheme.typography.labelMedium else MaterialTheme.typography.bodySmall
    val weight = if (header) FontWeight.SemiBold else FontWeight.Normal
    Row(Modifier.fillMaxWidth()) {
        Text(a, Modifier.weight(1.6f), style = style, fontWeight = weight)
        Text(b, Modifier.weight(1f), style = style, fontWeight = weight)
        Text(c, Modifier.weight(1f), style = style, fontWeight = weight)
    }
}
