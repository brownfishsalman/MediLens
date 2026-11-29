package com.biomedml.medilens.ui.screens

import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.format.FormatStyle
import java.util.Locale
import kotlin.math.roundToInt

private fun zoned(time: Long) = Instant.ofEpochMilli(time).atZone(ZoneId.systemDefault())

private val clock: DateTimeFormatter = DateTimeFormatter.ofLocalizedTime(FormatStyle.SHORT)

/** "Today, 14:32", "Yesterday, 09:10", "24 Nov, 18:02", "3 Mar 2025". */
fun relativeTime(time: Long): String {
    val t = zoned(time)
    val today = LocalDate.now(t.zone)
    val day = t.toLocalDate()
    return when {
        day == today -> "Today, ${t.format(clock)}"
        day == today.minusDays(1) -> "Yesterday, ${t.format(clock)}"
        day.year == today.year -> "${t.format(DateTimeFormatter.ofPattern("d MMM", Locale.getDefault()))}, ${t.format(clock)}"
        else -> t.format(DateTimeFormatter.ofPattern("d MMM yyyy", Locale.getDefault()))
    }
}

fun timeOfDay(time: Long): String = zoned(time).format(clock)

/** Heading for a day in History: "Today", "Yesterday", "Monday 24 November". */
fun dayLabel(time: Long): String {
    val t = zoned(time)
    val today = LocalDate.now(t.zone)
    val day = t.toLocalDate()
    return when {
        day == today -> "Today"
        day == today.minusDays(1) -> "Yesterday"
        day.year == today.year -> t.format(DateTimeFormatter.ofPattern("EEEE d MMMM", Locale.getDefault()))
        else -> t.format(DateTimeFormatter.ofPattern("d MMMM yyyy", Locale.getDefault()))
    }
}

/** A probability for people: "<1%", "42%", ">99%". */
fun percent(p: Float): String = when {
    p < 0.01f -> "<1%"
    p > 0.99f -> ">99%"
    else -> "${(p * 100).roundToInt()}%"
}
