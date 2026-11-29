package com.biomedml.medilens

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.net.Uri
import android.view.View
import androidx.compose.ui.test.SemanticsNodeInteraction
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.lifecycle.ViewModelProvider
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.robolectric.shadows.ShadowLooper
import java.io.File
import java.util.concurrent.TimeUnit

/**
 * Screenshots of the real app for the README, in light mode: the app runs under
 * Robolectric with its real models (desktop ONNX Runtime), real images and real results.
 * Skipped unless -PscreenshotsDir and -PscreenshotImages are given (see build.gradle.kts).
 */
@RunWith(AndroidJUnit4::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [36], qualifiers = "w412dp-h892dp-xxhdpi")
class ScreenshotTest {
    @get:Rule val compose = createEmptyComposeRule()

    private val out = System.getProperty("screenshotsDir")?.let(::File)
    private val images = System.getProperty("screenshotImages")?.let(::File)
    private lateinit var scenario: ActivityScenario<MainActivity>

    @Test
    fun screens() {
        assumeTrue("screenshots not requested", out != null && images != null)
        out!!.mkdirs()
        val ctx = ApplicationProvider.getApplicationContext<Context>()
        ctx.getSharedPreferences("medilens", Context.MODE_PRIVATE).edit()
            .putString("theme", "LIGHT").putBoolean("onboarded", false).commit()

        scenario = ActivityScenario.launch(MainActivity::class.java)
        compose.mainClock.autoAdvance = false
        lateinit var app: MediLensViewModel
        scenario.onActivity { app = ViewModelProvider(it)[MediLensViewModel::class.java] }

        waitFor("Welcome to MediLens")
        pump(1200)
        shot("1-welcome")
        scenario.onActivity { app.prefs.setOnboarded() }
        waitFor("What would you like to check?")
        pump(800)

        // Oldest first, so the home screen's recent checks end with the skin spots.
        check(app, "4 Can't be checked", "4-02", done = "MediLens can't check this image")
        shot("9-not-supported")
        check(app, "2 Chest X-rays", "2-03")
        shot("7-result-chest")
        check(app, "3 Brain MRI", "3-03")
        shot("8-result-brain")
        check(app, "1 Skin spots", "1-03")
        shot("6-result-mole")

        // A skin spot, all the way through: frame, analysis, result.
        open(app, "1 Skin spots", "1-02")
        waitFor("Check this image", clickable = true)
        pump(1000)
        shot("2-frame")
        click("Check this image")
        pump(1500)
        shot("3-analyzing")
        waitFor("What to do next", timeoutMs = 120_000)
        pump(1200)
        shot("4-result-melanoma")
        node("More details").performScrollTo()
        click("More details")
        pump(800)
        node("What MediLens considered").performScrollTo()
        pump(800)
        shot("5-details")

        // The tabs, with the checks above saved.
        scenario.onActivity { it.onBackPressedDispatcher.onBackPressed() }
        pump(1000)
        waitFor("What would you like to check?")
        pump(800)
        shot("10-home")
        click("History")
        pump(1000)
        shot("11-history")
        click("Settings")
        pump(1000)
        shot("12-settings")
        scenario.close()
    }

    private fun check(app: MediLensViewModel, folder: String, prefix: String, done: String = "What to do next") {
        open(app, folder, prefix)
        waitFor("Check this image", clickable = true)
        pump(800)
        click("Check this image")
        waitFor(done, timeoutMs = 120_000)
        pump(1500)
    }

    private fun open(app: MediLensViewModel, folder: String, prefix: String) {
        val file = File(images, folder).listFiles()!!.first { it.name.startsWith(prefix) }
        scenario.onActivity { app.open(Uri.fromFile(file)) }
        pump(100)
    }

    /** Lets virtual time pass: animations, coroutine delays, and the main thread's queue. */
    private fun pump(ms: Long) {
        var left = ms
        while (left > 0) {
            compose.mainClock.advanceTimeBy(16)
            ShadowLooper.idleMainLooper(16, TimeUnit.MILLISECONDS)
            left -= 16
        }
    }

    /** Waits (in real time, for the models running on background threads) until [text] shows. */
    private fun waitFor(text: String, clickable: Boolean = false, timeoutMs: Long = 30_000) {
        val end = System.currentTimeMillis() + timeoutMs
        val matcher = if (clickable) hasText(text) and hasClickAction() else hasText(text)
        while (compose.onAllNodes(matcher).fetchSemanticsNodes().isEmpty()) {
            check(System.currentTimeMillis() < end) { "\"$text\" didn't appear" }
            pump(32)
            Thread.sleep(5)
        }
    }

    private fun node(text: String): SemanticsNodeInteraction = compose.onAllNodesWithText(text).onFirst()

    private fun click(text: String) {
        compose.onAllNodes(hasText(text) and hasClickAction()).onFirst().performClick()
    }

    private fun androidx.compose.ui.test.SemanticsNodeInteractionCollection.onFirst() = this[0]

    private fun shot(name: String) {
        var view: View? = null
        scenario.onActivity { view = it.window.decorView }
        val v = view!!
        val bmp = Bitmap.createBitmap(v.width, v.height, Bitmap.Config.ARGB_8888)
        v.draw(Canvas(bmp))
        File(out, "$name.png").outputStream().use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
        println("screenshot $name ${bmp.width}x${bmp.height}")
    }
}
