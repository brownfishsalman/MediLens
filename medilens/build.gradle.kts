// Kotlin compilation is built into AGP 9 (no org.jetbrains.kotlin.android plugin);
// only the Compose compiler and serialization plugins are declared here.
plugins {
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.kotlin.compose) apply false
    alias(libs.plugins.kotlin.serialization) apply false
}
