plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

// The models come straight from the project's model folders, so the app always carries
// the current ones:
//   ../models/final     v2 (quality-first rebuild): <task>_fp32.onnx/.json, written by
//                       scripts/report_v2.py -> assets/models/<task>_v2.*
//   ../models/final_v1  v1 (MobileNetV3, int8 for phones): <task>_int8.onnx/.json
//                       -> assets/models/<task>_v1.*
val modelsFolder: File = rootProject.file("../models/final")
val modelsV1Folder: File = rootProject.file("../models/final_v1")

abstract class CopyModelAssets : DefaultTask() {
    @get:InputDirectory
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val modelsDir: DirectoryProperty

    @get:InputDirectory
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val modelsV1Dir: DirectoryProperty

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun copy() {
        val out = outputDir.get().asFile.resolve("models")
        out.deleteRecursively()
        out.mkdirs()
        val sources = listOf(Triple(modelsDir, "fp32", "v2"), Triple(modelsV1Dir, "int8", "v1"))
        for (task in listOf("router", "skin", "chest_xray", "brain_mri")) {
            for ((dir, kind, version) in sources) {
                for (ext in listOf("onnx", "json")) {
                    val src = dir.get().asFile.resolve("${task}_$kind.$ext")
                    if (!src.exists()) {
                        throw GradleException("Missing $src. Run scripts\\report_v2.py in the project folder first.")
                    }
                    src.copyTo(out.resolve("${task}_$version.$ext"), overwrite = true)
                }
            }
        }
    }
}

val copyModelAssets = tasks.register<CopyModelAssets>("copyModelAssets") {
    modelsDir.set(modelsFolder)
    modelsV1Dir.set(modelsV1Folder)
}

android {
    namespace = "com.biomedml.modeltester"
    // Current AndroidX releases require compiling against API 37 (as in the Dheu app).
    compileSdk = 37

    defaultConfig {
        applicationId = "com.biomedml.modeltester"
        minSdk = 28 // ImageDecoder (EXIF rotation, sRGB conversion, sampled JPEG decoding)
        targetSdk = 36
        versionCode = 2
        versionName = "0.2.0"
        buildConfigField("String", "ORT_VERSION", "\"${libs.versions.onnxruntime.get()}\"")
        // 64-bit ARM phones only (nearly every phone since ~2017); ONNX Runtime adds ~35 MB
        // per CPU type. Add "armeabi-v7a" for old 32-bit phones or "x86_64" for an emulator.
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

    // Compress ONNX Runtime's native library inside the APK (35 MB -> about a third);
    // Android unpacks it once at install.
    packaging {
        jniLibs { useLegacyPackaging = true }
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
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
val modelsV1DirPath: String = modelsV1Folder.absolutePath
tasks.withType<Test>().configureEach {
    systemProperty("modelsDir", modelsDirPath)
    systemProperty("modelsV1Dir", modelsV1DirPath)
    maxHeapSize = "2g"
    testLogging {
        events("passed", "failed", "skipped")
        showStandardStreams = true
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.exifinterface)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.ui.graphics)
    implementation(libs.compose.foundation)
    implementation(libs.compose.material3)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.onnxruntime.android)

    testImplementation(libs.junit)
    testImplementation(libs.onnxruntime.jvm)
}
