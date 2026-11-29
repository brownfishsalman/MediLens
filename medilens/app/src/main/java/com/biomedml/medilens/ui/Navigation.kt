package com.biomedml.medilens.ui

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedContentTransitionScope
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Snackbar
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.navigation.NavBackStackEntry
import androidx.navigation.NavDestination.Companion.hasRoute
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.NavHostController
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import androidx.navigation.toRoute
import com.biomedml.medilens.LocalApp
import com.biomedml.medilens.NavEvent
import com.biomedml.medilens.ui.screens.AboutScreen
import com.biomedml.medilens.ui.screens.AnalyzingScreen
import com.biomedml.medilens.ui.screens.FrameScreen
import com.biomedml.medilens.ui.screens.HistoryScreen
import com.biomedml.medilens.ui.screens.HomeScreen
import com.biomedml.medilens.ui.screens.OnboardingScreen
import com.biomedml.medilens.ui.screens.ResultScreen
import com.biomedml.medilens.ui.screens.SettingsScreen
import com.biomedml.medilens.ui.theme.Lens
import kotlinx.serialization.Serializable
import kotlin.reflect.KClass

@Serializable object HomeRoute
@Serializable object HistoryRoute
@Serializable object SettingsRoute
@Serializable object FrameRoute
@Serializable object AnalyzingRoute
@Serializable data class ResultRoute(val id: String, val fresh: Boolean)
@Serializable object AboutRoute

val LocalSnackbar = staticCompositionLocalOf<SnackbarHostState> { error("no snackbar host") }

/** First start: the three welcome pages; then the app. */
@Composable
fun App() {
    val app = LocalApp.current
    val onboarded by app.prefs.onboarded.collectAsStateWithLifecycle()
    AnimatedContent(
        onboarded,
        transitionSpec = { (fadeIn(tween(450)) + scaleIn(tween(450), initialScale = 0.97f)) togetherWith fadeOut(tween(250)) },
        label = "onboarding",
    ) { done ->
        if (done) MainNav() else OnboardingScreen(onDone = app.prefs::setOnboarded)
    }
}

// ---- motion -------------------------------------------------------------------
// Dheu's: a screen slides in from the right over the one before, which drifts a
// little to the left, and back out the same way; the back gesture drags the page
// (predictive back). Switching tabs cross-fades. The analysis fades in over the
// framing screen, and a result rises into view.

private val TAB_ROUTES = listOf(HomeRoute::class, HistoryRoute::class, SettingsRoute::class)
private const val SLIDE_MS = 280
private fun <T> slide() = tween<T>(SLIDE_MS, easing = FastOutSlowInEasing)
private fun <T> fade(ms: Int = 200) = tween<T>(ms, easing = FastOutSlowInEasing)
private fun NavBackStackEntry.isIn(routes: List<KClass<*>>) = routes.any { destination.hasRoute(it) }
private fun NavBackStackEntry.isRoute(route: KClass<*>) = destination.hasRoute(route)
private typealias Move = AnimatedContentTransitionScope<NavBackStackEntry>

private fun Move.pushIn(): EnterTransition = when {
    targetState.isIn(TAB_ROUTES) && initialState.isIn(TAB_ROUTES) -> fadeIn(fade(180))
    targetState.isRoute(AnalyzingRoute::class) -> fadeIn(fade(260))
    targetState.isRoute(ResultRoute::class) && initialState.isRoute(AnalyzingRoute::class) ->
        fadeIn(fade(360)) + slideInVertically(tween(420, easing = FastOutSlowInEasing)) { it / 12 }
    else -> slideInHorizontally(slide()) { it }
}

private fun Move.pushOut(): ExitTransition = when {
    targetState.isIn(TAB_ROUTES) && initialState.isIn(TAB_ROUTES) -> fadeOut(fade(180))
    targetState.isRoute(AnalyzingRoute::class) -> fadeOut(fade(260))
    initialState.isRoute(AnalyzingRoute::class) -> fadeOut(fade(240)) + scaleOut(fade(240), targetScale = 0.98f)
    else -> slideOutHorizontally(slide()) { -it / 4 }
}

private fun Move.popIn(): EnterTransition = when {
    initialState.isIn(TAB_ROUTES) && targetState.isIn(TAB_ROUTES) -> fadeIn(fade(180))
    else -> slideInHorizontally(slide()) { -it / 4 }
}

private fun Move.popOut(): ExitTransition = when {
    initialState.isIn(TAB_ROUTES) && targetState.isIn(TAB_ROUTES) -> fadeOut(fade(180))
    initialState.isRoute(AnalyzingRoute::class) -> fadeOut(fade(220)) + slideOutVertically(fade(220)) { it / 16 }
    else -> slideOutHorizontally(slide()) { it }
}

private data class Tab(val route: Any, val routeClass: KClass<*>, val label: String, val icon: ImageVector)

/** Bottom-bar tabs keep their own back stacks, like Dheu's. */
private fun NavHostController.tab(route: Any) = navigate(route) {
    popUpTo(graph.findStartDestination().id) { saveState = true }
    launchSingleTop = true
    restoreState = true
}

@Composable
private fun MainNav() {
    val app = LocalApp.current
    val haptics = LocalHaptics.current
    val controller = rememberNavController()
    val entry by controller.currentBackStackEntryAsState()
    val snackbar = remember { SnackbarHostState() }
    val c = Lens.colors
    val tabs = listOf(
        Tab(HomeRoute, HomeRoute::class, "Check", Icons.Scan),
        Tab(HistoryRoute, HistoryRoute::class, "History", Icons.History),
        Tab(SettingsRoute, SettingsRoute::class, "Settings", Icons.Settings),
    )
    val showBar = entry?.isIn(TAB_ROUTES) == true
    val current = tabs.firstOrNull { entry?.destination?.hasRoute(it.routeClass) == true }
    var lastTab by remember { mutableStateOf<KClass<*>>(HomeRoute::class) }
    SideEffect { if (current != null) lastTab = current.routeClass }
    // Pages keep room for the bar themselves, so it appearing never resizes a sliding page.
    val density = LocalDensity.current
    val navInset = WindowInsets.navigationBars.asPaddingValues().calculateBottomPadding()
    var barHeight by remember { mutableStateOf(navInset + 80.dp) }

    // Opening a photo (from any screen, or shared from another app) and finishing a check.
    LaunchedEffect(controller) {
        app.events.collect { e ->
            when (e) {
                NavEvent.ToFrame -> controller.navigate(FrameRoute) {
                    popUpTo<HomeRoute>()
                    launchSingleTop = true
                }
                is NavEvent.ToResult -> controller.navigate(ResultRoute(e.id, fresh = true)) {
                    popUpTo<AnalyzingRoute> { inclusive = true }
                }
            }
        }
    }

    val picker = rememberPicker { app.open(it) }

    CompositionLocalProvider(LocalSnackbar provides snackbar) {
        Scaffold(
            containerColor = c.canvas,
            contentWindowInsets = WindowInsets(0, 0, 0, 0),
            snackbarHost = {
                SnackbarHost(snackbar, Modifier.padding(bottom = if (showBar) 0.dp else navInset)) { data ->
                    Snackbar(data, containerColor = c.ink, contentColor = c.canvas, actionColor = Lens.colors.brandSoft, shape = MaterialTheme.shapes.medium)
                }
            },
            bottomBar = {
                AnimatedVisibility(showBar, enter = fadeIn(fade()), exit = fadeOut(fade())) {
                    Column(Modifier.onSizeChanged { if (it.height > 0) barHeight = with(density) { it.height.toDp() } }) {
                        HorizontalDivider(color = c.line)
                        NavigationBar(containerColor = c.surface, tonalElevation = 0.dp) {
                            tabs.forEach { tab ->
                                val selected = (current?.routeClass ?: lastTab) == tab.routeClass
                                NavigationBarItem(
                                    selected = selected,
                                    onClick = {
                                        if (!selected) haptics.tick()
                                        controller.tab(tab.route)
                                    },
                                    icon = { Icon(tab.icon, tab.label, modifier = Modifier.size(24.dp)) },
                                    label = { Text(tab.label, style = MaterialTheme.typography.labelMedium) },
                                    alwaysShowLabel = true,
                                    colors = NavigationBarItemDefaults.colors(
                                        selectedIconColor = c.ink, selectedTextColor = c.ink,
                                        unselectedIconColor = c.inkMuted, unselectedTextColor = c.inkMuted,
                                        indicatorColor = c.surface2,
                                    ),
                                )
                            }
                        }
                    }
                }
            },
        ) { _ ->
            NavHost(
                controller,
                startDestination = HomeRoute,
                enterTransition = { pushIn() },
                exitTransition = { pushOut() },
                popEnterTransition = { popIn() },
                popExitTransition = { popOut() },
                predictivePopEnterTransition = { popIn() },
                predictivePopExitTransition = { popOut() },
            ) {
                composable<HomeRoute> {
                    Page(barHeight) {
                        HomeScreen(
                            picker = picker,
                            onOpenHistory = { controller.tab(HistoryRoute) },
                            onOpenResult = { controller.navigate(ResultRoute(it, fresh = false)) },
                        )
                    }
                }
                composable<HistoryRoute> {
                    Page(barHeight) {
                        HistoryScreen(
                            picker = picker,
                            onOpen = { controller.navigate(ResultRoute(it, fresh = false)) },
                            onSettings = { controller.tab(SettingsRoute) },
                        )
                    }
                }
                composable<SettingsRoute> {
                    Page(barHeight) { SettingsScreen(onAbout = { controller.navigate(AboutRoute) }) }
                }
                composable<AboutRoute> { Page { AboutScreen(onBack = { controller.popBackStack() }) } }
                composable<FrameRoute> {
                    Page {
                        FrameScreen(
                            onBack = {
                                app.closePhoto()
                                controller.popBackStack()
                            },
                            onChecking = {
                                controller.navigate(AnalyzingRoute) { popUpTo<FrameRoute> { inclusive = true } }
                            },
                        )
                    }
                }
                composable<AnalyzingRoute> {
                    Page {
                        AnalyzingScreen(
                            onCancel = {
                                app.cancelCheck()
                                controller.popBackStack()
                            },
                            picker = picker,
                        )
                    }
                }
                composable<ResultRoute> {
                    val r = it.toRoute<ResultRoute>()
                    Page {
                        ResultScreen(
                            id = r.id,
                            fresh = r.fresh,
                            picker = picker,
                            onBack = { controller.popBackStack() },
                        )
                    }
                }
            }
        }
    }
}

/** An opaque screen (a sliding page never shows the one beneath), with room for the bottom bar when it has one. */
@Composable
private fun Page(barHeight: Dp = 0.dp, content: @Composable () -> Unit) {
    Box(Modifier.fillMaxSize().background(Lens.colors.canvas).padding(bottom = barHeight)) { content() }
}
