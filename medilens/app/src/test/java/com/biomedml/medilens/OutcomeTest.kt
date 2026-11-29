package com.biomedml.medilens

import com.biomedml.medilens.data.Category
import com.biomedml.medilens.data.Check
import com.biomedml.medilens.data.Confidence
import com.biomedml.medilens.data.Findings
import com.biomedml.medilens.data.Level
import com.biomedml.medilens.data.Outcome
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** The plain-language layer: what a set of probabilities turns into on the result screen. */
class OutcomeTest {
    private val router = mapOf("skin" to 0.97f, "chest_xray" to 0.01f, "brain_mri" to 0.01f, "other" to 0.01f)

    private fun skin(vararg p: Pair<String, Float>, routerProbs: Map<String, Float> = router) =
        Check("id", 0L, routerProbs, "skin", mapOf("mel" to 0f, "nv" to 0f, "bcc" to 0f, "akiec" to 0f, "bkl" to 0f, "df" to 0f, "vasc" to 0f) + p.toMap())

    @Test
    fun everyModelClassHasWording() {
        val modelsDir = File(System.getProperty("modelsDir") ?: error("modelsDir not set"))
        for (category in Category.entries) {
            val json = Json.parseToJsonElement(File(modelsDir, "${category.key}_fp32.json").readText()).jsonObject
            val classes = json.getValue("classes").jsonArray.map { it.jsonPrimitive.content }
            for (k in classes) Findings.of(category, k) // throws when missing
            assertEquals("${category.key}: wording for classes the model doesn't have",
                classes.toSet(), Findings.all.filter { it.category == category }.map { it.key }.toSet())
        }
        val routerJson = Json.parseToJsonElement(File(modelsDir, "router_fp32.json").readText()).jsonObject
        val routerClasses = routerJson.getValue("classes").jsonArray.map { it.jsonPrimitive.content }
        assertEquals(Category.entries.map { it.key } + "other", routerClasses)
    }

    @Test
    fun confidentMoleIsLowConcern() {
        val o = Outcome.of(skin("nv" to 0.9f, "mel" to 0.05f, "bkl" to 0.05f)) as Outcome.Result
        assertEquals("nv", o.finding.key)
        assertEquals(Level.LOW, o.level)
        assertEquals(Confidence.HIGH, o.confidence)
        assertNull(o.caution)
        assertNull(o.alternative)
        assertTrue(!o.typeUncertain)
    }

    @Test
    fun likelyMelanomaBehindAMoleRaisesConcern() {
        val o = Outcome.of(skin("nv" to 0.6f, "mel" to 0.3f, "bkl" to 0.1f)) as Outcome.Result
        assertEquals("nv", o.finding.key)
        assertEquals(Level.CHECKUP, o.level) // raised from low concern
        assertNotNull(o.caution)
        assertTrue(o.caution!!.contains("melanoma"))
        assertEquals(Confidence.MEDIUM, o.confidence)
    }

    @Test
    fun unlikelyMelanomaAddsNoCaution() {
        val o = Outcome.of(skin("nv" to 0.85f, "mel" to 0.1f, "bkl" to 0.05f)) as Outcome.Result
        assertNull(o.caution)
        assertEquals(Level.LOW, o.level)
    }

    @Test
    fun melanomaIsSeeADoctor() {
        val o = Outcome.of(skin("mel" to 0.7f, "nv" to 0.3f)) as Outcome.Result
        assertEquals(Level.DOCTOR, o.level)
        assertNull(o.caution) // already the most serious level
    }

    @Test
    fun lowConfidenceOffersTheRunnerUp() {
        val o = Outcome.of(skin("bkl" to 0.45f, "nv" to 0.4f, "mel" to 0.15f)) as Outcome.Result
        assertEquals(Confidence.LOW, o.confidence)
        assertEquals("nv", o.alternative?.key)
        assertEquals(listOf("bkl", "nv", "mel"), o.ranked.take(3).map { it.first.key })
    }

    @Test
    fun uncertainImageTypeIsFlaggedUnlessTheUserChose() {
        val unsure = mapOf("skin" to 0.6f, "chest_xray" to 0.1f, "brain_mri" to 0.1f, "other" to 0.2f)
        val o = Outcome.of(skin("nv" to 0.9f, "mel" to 0.1f, routerProbs = unsure)) as Outcome.Result
        assertTrue(o.typeUncertain)
        val chosen = Outcome.of(skin("nv" to 0.9f, "mel" to 0.1f, routerProbs = unsure).copy(typeChosenByUser = true)) as Outcome.Result
        assertTrue(!chosen.typeUncertain)
    }

    @Test
    fun noSpecialistMeansNotSupportedOrAsk() {
        val other = mapOf("skin" to 0.02f, "chest_xray" to 0.01f, "brain_mri" to 0.01f, "other" to 0.96f)
        assertTrue(Outcome.of(Check("a", 0L, other)) is Outcome.NotSupported)
        val unsure = mapOf("skin" to 0.35f, "chest_xray" to 0.05f, "brain_mri" to 0.15f, "other" to 0.45f)
        assertTrue(Outcome.of(Check("b", 0L, unsure)) is Outcome.AskType)
    }

    @Test
    fun chestAndBrainWording() {
        val chest = Outcome.of(Check("c", 0L, mapOf("chest_xray" to 0.99f), "chest_xray",
            mapOf("NORMAL" to 0.1f, "PNEUMONIA" to 0.8f, "OTHER_ABNORMAL" to 0.1f))) as Outcome.Result
        assertEquals(Level.DOCTOR, chest.level)
        assertEquals(Category.CHEST, chest.category)
        val brain = Outcome.of(Check("d", 0L, mapOf("brain_mri" to 0.99f), "brain_mri",
            mapOf("glioma" to 0.02f, "meningioma" to 0.02f, "notumor" to 0.95f, "pituitary" to 0.01f))) as Outcome.Result
        assertEquals(Level.LOW, brain.level)
        assertEquals("No signs of a brain tumour", brain.finding.headline)
    }

    @Test
    fun confidenceBoundaries() {
        assertEquals(Confidence.HIGH, Confidence.of(0.8f))
        assertEquals(Confidence.MEDIUM, Confidence.of(0.79f))
        assertEquals(Confidence.MEDIUM, Confidence.of(0.55f))
        assertEquals(Confidence.LOW, Confidence.of(0.54f))
    }

    @Test
    fun historySurvivesASaveAndLoad() {
        val check = skin("nv" to 0.9f, "mel" to 0.1f).copy(id = "x1", time = 1764160000000L, typeChosenByUser = true)
        val text = Json.encodeToString(listOf(check))
        val back = Json.decodeFromString<List<Check>>(text)
        assertEquals(listOf(check), back)
        assertEquals(check.scores.keys.toList(), back[0].scores.keys.toList()) // class order kept
    }
}
