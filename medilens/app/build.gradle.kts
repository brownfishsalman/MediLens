plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.kotlin.serialization)
}

// The v2 models come straight from the project's final folder (written by
// scripts/report_v2.py): ../models/final/<task>_fp32.onnx/.json -> assets/models/<task>.*
val modelsFolder: File = rootProject.file("../models/final")

abstract class CopyModelAssets : DefaultTask() {
    @get:InputDirectory
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val modelsDir: DirectoryProperty

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun copy() {
        val out = outputDir.get().asFile.resolve("models")
        out.deleteRecursively()
        out.mkdirs()
        for (task in listOf("router", "skin", "chest_xray", "brain_mri")) {
            for (ext in listOf("onnx", "json")) {
                val src = modelsDir.get().asFile.resolve("${task}_fp32.$ext")
                if (!src.exists()) {
                    throw GradleException("Missing $src. Run scripts\\report_v2.py in the project folder first.")
                }
                src.copyTo(out.resolve("$task.$ext"), overwrite = true)
            }
        }
    }
}

val copyModelAssets = tasks.register<CopyModelAssets>("copyModelAssets") {
    modelsDir.set(modelsFolder)
}

android {
    namespace = "com.biomedml.medilens"
    // Current AndroidX releases require compiling against API 37 (as in the Dheu app).
    compileSdk = 37

    defaultConfig {
        applicationId = "com.biomedml.medilens"
        minSdk = 28 // ImageDecoder (EXIF rotation, sampled JPEG decoding)
        targetSdk = 36
        versionCode = 2
        versionName = "1.0.1"
        // 64-bit ARM phones only (nearly every phone since ~2017).
        ndk { abiFilters += listOf("arm64-v8a") }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    // Models are copied out of the APK once; storing them uncompressed makes that faster.
    androidResources {
        noCompress += "onnx"
    }

    // Compress ONNX Runtime's native library inside the APK; Android unpacks it once at install.
    packaging {
        jniLibs { useLegacyPackaging = true }
    }

    // The test images and Python reference outputs are shared with Model Tester.
    sourceSets {
        getByName("test").resources.directories.add("../../android/app/src/test/resources")
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
        // ScreenshotTest runs the real app (resources and models) under Robolectric.
        unitTests.isIncludeAndroidResources = true
    }
}

androidComponents {
    onVariants { variant ->
        variant.sources.assets?.addGeneratedSourceDirectory(copyModelAssets, CopyModelAssets::outputDir)
    }
}

kotlin {
    compilerOptions {
        optIn.addAll(
            "androidx.compose.material3.ExperimentalMaterial3Api",
            "androidx.compose.foundation.layout.ExperimentalLayoutApi",
            "androidx.compose.animation.ExperimentalSharedTransitionApi",
        )
    }
}

// The JVM unit tests run the same models with the desktop ONNX Runtime build. Both builds
// contain the same ai.onnxruntime classes, so the phone build is kept off the test classpath.
configurations.configureEach {
    if (name.contains("UnitTest")) {
        exclude(group = "com.microsoft.onnxruntime", module = "onnxruntime-android")
    }
}

val modelsDirPath: String = modelsFolder.absolutePath
// Screenshots for the README (skipped unless asked for):
//   .\gradlew.bat testDebugUnitTest --tests "*ScreenshotTest" -PscreenshotsDir=<output folder> -PscreenshotImages=<folder from scripts\make_demo_images.py>
val screenshotsDir: String? = providers.gradleProperty("screenshotsDir").orNull
val screenshotImages: String? = providers.gradleProperty("screenshotImages").orNull
tasks.withType<Test>().configureEach {
    systemProperty("modelsDir", modelsDirPath)
    screenshotsDir?.let { systemProperty("screenshotsDir", it) }
    screenshotImages?.let { systemProperty("screenshotImages", it) }
    maxHeapSize = "4g"
    testLogging {
        events("passed", "failed", "skipped")
        showStandardStreams = true
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.core.splashscreen)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.navigation.compose)
    implementation(libs.androidx.exifinterface)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.ui.graphics)
    implementation(libs.compose.foundation)
    implementation(libs.compose.material3)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.kotlinx.serialization.json)
    implementation(libs.onnxruntime.android)

    testImplementation(libs.junit)
    testImplementation(libs.onnxruntime.jvm)
    testImplementation(libs.robolectric)
    testImplementation(platform(libs.compose.bom))
    testImplementation(libs.compose.ui.test.junit4)
}
