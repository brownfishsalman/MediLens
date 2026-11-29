package com.biomedml.medilens.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import com.biomedml.medilens.ui.theme.Lens
import java.io.File

/** Opens the camera or the photo picker; the chosen image goes to [onPicked]. */
class Picker(val takePhoto: () -> Unit, val choosePhoto: () -> Unit)

@Composable
fun rememberPicker(onPicked: (Uri) -> Unit): Picker {
    val context = LocalContext.current
    val picked by rememberUpdatedState(onPicked)
    var cameraUri by rememberSaveable { mutableStateOf<Uri?>(null) }
    val camera = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        if (ok) cameraUri?.let { picked(it) }
    }
    val gallery = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let { picked(it) }
    }
    return remember(camera, gallery) {
        Picker(
            takePhoto = {
                // One photo at a time in cache/camera/; the previous one was already read.
                val dir = File(context.cacheDir, "camera").apply { mkdirs() }
                dir.listFiles()?.forEach { it.delete() }
                val file = File(dir, "photo-${System.currentTimeMillis()}.jpg")
                val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
                cameraUri = uri
                runCatching { camera.launch(uri) }
            },
            choosePhoto = {
                gallery.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
            },
        )
    }
}

/** "Check another image": the two ways to get one, in a bottom sheet. */
@Composable
fun PickSheet(picker: Picker, onDismiss: () -> Unit) {
    val c = Lens.colors
    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
        containerColor = c.surface,
        contentColor = c.ink,
    ) {
        Column(
            Modifier.fillMaxWidth().padding(horizontal = 20.dp).padding(bottom = 16.dp).navigationBarsPadding(),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text("Check another image", style = MaterialTheme.typography.titleLarge)
            Spacer(Modifier.height(2.dp))
            PrimaryButton("Take a photo", { onDismiss(); picker.takePhoto() }, Modifier.fillMaxWidth(), icon = Icons.Camera, big = true)
            SecondaryButton("Choose from your photos", { onDismiss(); picker.choosePhoto() }, Modifier.fillMaxWidth(), icon = Icons.Image, big = true)
        }
    }
}
