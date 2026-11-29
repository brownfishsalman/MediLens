package com.biomedml.medilens.data

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

enum class ThemeMode(val label: String) { SYSTEM("Auto"), LIGHT("Light"), DARK("Dark") }

/** The few settings MediLens keeps, on this phone only. */
class Prefs(context: Context) {
    private val sp = context.getSharedPreferences("medilens", Context.MODE_PRIVATE)

    private val _onboarded = MutableStateFlow(sp.getBoolean(ONBOARDED, false))
    val onboarded: StateFlow<Boolean> = _onboarded.asStateFlow()

    private val _theme = MutableStateFlow(
        runCatching { ThemeMode.valueOf(sp.getString(THEME, null) ?: "") }.getOrDefault(ThemeMode.SYSTEM),
    )
    val theme: StateFlow<ThemeMode> = _theme.asStateFlow()

    private val _haptics = MutableStateFlow(sp.getBoolean(HAPTICS, true))
    val haptics: StateFlow<Boolean> = _haptics.asStateFlow()

    private val _saveHistory = MutableStateFlow(sp.getBoolean(SAVE_HISTORY, true))
    val saveHistory: StateFlow<Boolean> = _saveHistory.asStateFlow()

    fun setOnboarded() {
        sp.edit().putBoolean(ONBOARDED, true).apply()
        _onboarded.value = true
    }

    fun setTheme(mode: ThemeMode) {
        sp.edit().putString(THEME, mode.name).apply()
        _theme.value = mode
    }

    fun setHaptics(on: Boolean) {
        sp.edit().putBoolean(HAPTICS, on).apply()
        _haptics.value = on
    }

    fun setSaveHistory(on: Boolean) {
        sp.edit().putBoolean(SAVE_HISTORY, on).apply()
        _saveHistory.value = on
    }

    private companion object {
        const val ONBOARDED = "onboarded"
        const val THEME = "theme"
        const val HAPTICS = "haptics"
        const val SAVE_HISTORY = "save_history"
    }
}
