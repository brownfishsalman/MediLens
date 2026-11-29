package com.biomedml.medilens.data

import android.graphics.Bitmap
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File

/**
 * Past checks, kept only in the app's private storage on this phone (Android removes
 * them when the app is uninstalled; allowBackup is off, so they never reach a cloud backup):
 * history/checks.json plus history/<id>.jpg, the image the model saw.
 * Called from one background thread at a time.
 */
class HistoryStore(filesDir: File) {
    private val dir = File(filesDir, "history").apply { mkdirs() }
    private val index = File(dir, "checks.json")
    private val json = Json { ignoreUnknownKeys = true }

    fun load(): List<Check> = try {
        if (index.exists()) json.decodeFromString<List<Check>>(index.readText()).sortedByDescending { it.time } else emptyList()
    } catch (e: Exception) {
        emptyList() // a damaged file must not stop the app; the next save replaces it
    }

    /** Written to a temporary file first, so a crash mid-write never loses the history. */
    fun save(checks: List<Check>) {
        val tmp = File(dir, "checks.json.tmp")
        tmp.writeText(json.encodeToString(checks))
        if (!tmp.renameTo(index)) {
            index.delete()
            check(tmp.renameTo(index)) { "could not save the history" }
        }
    }

    fun imageFile(id: String) = File(dir, "$id.jpg")

    fun saveImage(id: String, bitmap: Bitmap) {
        val tmp = File(dir, "$id.jpg.tmp")
        tmp.outputStream().use { bitmap.compress(Bitmap.CompressFormat.JPEG, 92, it) }
        tmp.renameTo(imageFile(id))
    }

    fun deleteImage(id: String) {
        imageFile(id).delete()
    }

    /** Everything, including images of checks that were never added to the list. */
    fun deleteAll() {
        dir.listFiles()?.forEach { it.delete() }
    }
}
