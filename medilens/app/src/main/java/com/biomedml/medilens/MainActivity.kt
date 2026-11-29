package com.biomedml.medilens

import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.core.content.IntentCompat
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.biomedml.medilens.ui.App
import com.biomedml.medilens.ui.LocalHaptics
import com.biomedml.medilens.ui.rememberHaptics
import com.biomedml.medilens.ui.theme.MediLensTheme
import com.biomedml.medilens.ui.theme.isDark

val LocalApp = staticCompositionLocalOf<MediLensViewModel> { error("MediLensViewModel not provided") }

class MainActivity : ComponentActivity() {
    private val app: MediLensViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        installSplashScreen()
        super.onCreate(savedInstanceState)
        if (savedInstanceState == null) handleShare(intent)
        setContent {
            val theme by app.prefs.theme.collectAsStateWithLifecycle()
            val vibration by app.prefs.haptics.collectAsStateWithLifecycle()
            MediLensTheme(theme) {
                val dark = isDark(theme)
                // Status and navigation bar icons follow the app's theme, not only the phone's.
                LaunchedEffect(dark) {
                    val style = if (dark) SystemBarStyle.dark(Color.TRANSPARENT)
                    else SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT)
                    enableEdgeToEdge(statusBarStyle = style, navigationBarStyle = style)
                }
                CompositionLocalProvider(LocalApp provides app, LocalHaptics provides rememberHaptics(vibration)) {
                    App()
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleShare(intent)
    }

    /** An image shared from the gallery or another app ("Share → MediLens"). */
    private fun handleShare(intent: Intent?) {
        if (intent?.action != Intent.ACTION_SEND) return
        val uri = IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java) ?: return
        app.open(uri)
    }
}
