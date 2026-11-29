package com.biomedml.medilens.data

import kotlinx.serialization.Serializable

/**
 * One check as it is kept in History: the models' probabilities, not the wording, so the
 * explanation always follows the app's current text (see Outcome). The image the model
 * saw is stored next to it as <id>.jpg.
 */
@Serializable
data class Check(
    val id: String,
    val time: Long,
    /** Router probabilities by class key: skin, chest_xray, brain_mri, other. */
    val router: Map<String, Float>,
    /** The specialist that ran (skin, chest_xray, brain_mri), or null if none ran. */
    val task: String? = null,
    /** The specialist's probabilities by class key, in the model's class order. */
    val scores: Map<String, Float> = emptyMap(),
    /** True when the person told MediLens what kind of image it is. */
    val typeChosenByUser: Boolean = false,
)
