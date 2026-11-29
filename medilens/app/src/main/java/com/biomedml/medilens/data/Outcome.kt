package com.biomedml.medilens.data

/** The kinds of image MediLens can check, with the router's class key. */
enum class Category(val key: String, val label: String, val labelLower: String) {
    SKIN("skin", "Skin spot", "a skin spot"),
    CHEST("chest_xray", "Chest X-ray", "a chest X-ray"),
    BRAIN("brain_mri", "Brain MRI", "a brain MRI scan");

    companion object {
        fun of(key: String?): Category? = entries.firstOrNull { it.key == key }
    }
}

/** How much a result should worry someone, shown as a coloured label. */
enum class Level(val label: String) {
    LOW("Low concern"),
    CHECKUP("Worth a check-up"),
    DOCTOR("See a doctor soon"),
}

/** The model's certainty in words (calibrated probabilities, so 80% means right about 4 in 5 times). */
enum class Confidence(val label: String, val bars: Int) {
    HIGH("MediLens is fairly sure", 3),
    MEDIUM("MediLens is somewhat sure", 2),
    LOW("MediLens isn't sure", 1);

    companion object {
        fun of(p: Float) = when {
            p >= 0.8f -> HIGH
            p >= 0.55f -> MEDIUM
            else -> LOW
        }
    }
}

/** What one model class means for a person, in plain words. */
class Finding(
    val category: Category,
    val key: String,
    /** Short name for lists ("Mole"). */
    val name: String,
    val headline: String,
    val explanation: String,
    val advice: String,
    val level: Level,
)

object Findings {
    private fun skin(key: String, name: String, headline: String, explanation: String, advice: String, level: Level) =
        Finding(Category.SKIN, key, name, headline, explanation, advice, level)

    private fun chest(key: String, name: String, headline: String, explanation: String, advice: String, level: Level) =
        Finding(Category.CHEST, key, name, headline, explanation, advice, level)

    private fun brain(key: String, name: String, headline: String, explanation: String, advice: String, level: Level) =
        Finding(Category.BRAIN, key, name, headline, explanation, advice, level)

    val all: List<Finding> = listOf(
        skin(
            "mel", "Melanoma", "Possible melanoma",
            "Melanoma is a serious type of skin cancer. MediLens can be wrong, but spots that look like this should always be checked.",
            "Book an appointment with your doctor or a dermatologist within the next couple of weeks. Point out this spot and any changes in its size, shape or colour.",
            Level.DOCTOR,
        ),
        skin(
            "nv", "Mole", "Looks like a common mole",
            "Moles are very common and almost always harmless.",
            "Keep an eye on it. See a doctor if it changes in size, shape or colour, bleeds, itches, or looks different from your other moles.",
            Level.LOW,
        ),
        skin(
            "bcc", "Basal cell carcinoma", "Possible basal cell carcinoma",
            "This is the most common skin cancer. It grows slowly, rarely spreads, and is very treatable when found early.",
            "Make an appointment with your doctor in the next few weeks to have it checked.",
            Level.DOCTOR,
        ),
        skin(
            "akiec", "Sun-damage spot", "Possible sun-damage spot",
            "Actinic keratosis is a rough, scaly patch caused by years of sun. Some turn into a skin cancer called squamous cell carcinoma, and a photo can't always tell the two apart.",
            "Show it to your doctor in the next few weeks. Treatment is usually quick and simple.",
            Level.DOCTOR,
        ),
        skin(
            "bkl", "Harmless skin growth", "Looks like a harmless skin growth",
            "Seborrhoeic keratoses and similar spots are common growths that appear with age. They can look worrying, but they are not cancer.",
            "No treatment is needed. See a doctor if it bleeds, grows quickly or you're unsure.",
            Level.LOW,
        ),
        skin(
            "df", "Dermatofibroma", "Looks like a dermatofibroma",
            "A small, firm, harmless bump in the skin, often on the legs. It can stay for years.",
            "No treatment is needed. MediLens is less reliable with this kind of spot, so ask a doctor if you're unsure.",
            Level.LOW,
        ),
        skin(
            "vasc", "Blood-vessel spot", "Looks like a blood-vessel spot",
            "Cherry angiomas and similar red or purple spots are made of tiny blood vessels and are usually harmless.",
            "No treatment is needed. See a doctor if it bleeds often or changes quickly.",
            Level.LOW,
        ),
        chest(
            "NORMAL", "Normal", "This X-ray looks normal",
            "MediLens found no signs of pneumonia or of the other changes it knows.",
            "An X-ray is only one part of a check. If you have a cough, fever, chest pain or shortness of breath, see a doctor anyway.",
            Level.LOW,
        ),
        chest(
            "PNEUMONIA", "Pneumonia", "Signs that may mean pneumonia",
            "Pneumonia is an infection that inflames the lungs. It usually needs treatment.",
            "Please see a doctor soon, especially if you have a fever, a cough or trouble breathing. If breathing is very hard, call emergency services.",
            Level.DOCTOR,
        ),
        chest(
            "OTHER_ABNORMAL", "Other change", "Something on this X-ray looks unusual",
            "MediLens sees a change that doesn't look like typical pneumonia. It could be many things, from an infection to harmless old scars.",
            "Ask a doctor to look at this X-ray and explain it, sooner if you feel unwell.",
            Level.CHECKUP,
        ),
        brain(
            "notumor", "No tumour", "No signs of a brain tumour",
            "MediLens didn't find the three kinds of brain tumour it knows: glioma, meningioma and pituitary tumour.",
            "MediLens can't check for other conditions. Your doctor's report on the full scan is what counts.",
            Level.LOW,
        ),
        brain(
            "glioma", "Glioma", "Possible glioma",
            "A glioma is a tumour that starts in the brain's supporting cells.",
            "Please talk to your doctor about this scan as soon as you can.",
            Level.DOCTOR,
        ),
        brain(
            "meningioma", "Meningioma", "Possible meningioma",
            "A meningioma grows from the layers that cover the brain. Most grow slowly and are not cancer.",
            "Please talk to your doctor about this scan. Many meningiomas only need regular check-ups.",
            Level.DOCTOR,
        ),
        brain(
            "pituitary", "Pituitary tumour", "Possible pituitary tumour",
            "A growth on the pituitary gland at the base of the brain. Most are not cancer, but they can affect hormones or eyesight.",
            "Please talk to your doctor about this scan.",
            Level.DOCTOR,
        ),
    )

    fun of(category: Category, key: String): Finding =
        all.firstOrNull { it.category == category && it.key == key } ?: error("no wording for ${category.key}:$key")
}

/** What the result screen says about a check. */
sealed interface Outcome {
    /** The router's probability that the image is this category. */
    val router: Map<String, Float>

    /** A specialist ran. [ranked] is every possible finding, most likely first. */
    class Result(
        override val router: Map<String, Float>,
        val category: Category,
        val ranked: List<Pair<Finding, Float>>,
        val confidence: Confidence,
        val level: Level,
        /** Set when a more serious finding is also fairly likely. */
        val caution: String?,
        /** The next most likely finding, shown when MediLens isn't sure. */
        val alternative: Finding?,
        /** True when MediLens wasn't sure about the kind of image (and the person didn't choose). */
        val typeUncertain: Boolean,
        val typeChosenByUser: Boolean,
    ) : Outcome {
        val finding: Finding get() = ranked.first().first
        val probability: Float get() = ranked.first().second
    }

    /** The router says this isn't a skin spot, chest X-ray or brain MRI. */
    class NotSupported(override val router: Map<String, Float>) : Outcome

    /** The router can't tell what kind of image this is; the person is asked. */
    class AskType(override val router: Map<String, Float>) : Outcome

    companion object {
        /** Router probability needed to run a specialist without asking. */
        const val TYPE_SURE = 0.5f

        /** Below this the result says "Not sure this is a …" and offers to change it. */
        const val TYPE_CONFIDENT = 0.8f

        /** A serious finding this likely, behind a less serious one, adds a caution. */
        const val CAUTION = 0.2f

        fun of(check: Check): Outcome {
            val category = Category.of(check.task)
            if (category == null || check.scores.isEmpty()) {
                val top = check.router.maxByOrNull { it.value }
                return if (top != null && top.key == "other" && top.value >= TYPE_SURE) NotSupported(check.router)
                else AskType(check.router)
            }
            val ranked = check.scores.entries
                .map { Findings.of(category, it.key) to it.value }
                .sortedByDescending { it.second }
            val (top, p) = ranked.first()
            val confidence = Confidence.of(p)
            val serious = ranked.drop(1).firstOrNull { it.first.level == Level.DOCTOR && it.second >= CAUTION }
            val caution = if (top.level != Level.DOCTOR && serious != null) {
                "MediLens also sees some signs of ${serious.first.name.lowercase()}. If you're unsure, have it checked by a doctor."
            } else null
            val level = if (caution != null && top.level == Level.LOW) Level.CHECKUP else top.level
            return Result(
                router = check.router,
                category = category,
                ranked = ranked,
                confidence = confidence,
                level = level,
                caution = caution,
                alternative = if (confidence == Confidence.LOW) ranked.getOrNull(1)?.first else null,
                typeUncertain = !check.typeChosenByUser && (check.router[category.key] ?: 0f) < TYPE_CONFIDENT,
                typeChosenByUser = check.typeChosenByUser,
            )
        }
    }
}
