import SwiftUI
import AppKit
import Combine
import SightlineCore

@main
struct SightlineApp: App {
    @NSApplicationDelegateAdaptor(SightlineAppDelegate.self) private var appDelegate
    @StateObject private var coordinator = AppCoordinator()

    var body: some Scene {
        Window("Sightline", id: "dashboard") {
            ControlDashboardView(
                engine: coordinator.engine,
                permissions: coordinator.permissions,
                coordinator: coordinator
            )
            .onAppear {
                let coord = coordinator
                appDelegate.onReopenRequested = { [weak coord] in
                    coord?.showDashboardWindow()
                }
            }
        }
        .defaultSize(width: 432, height: 590)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .appSettings) {
                Button("Settings…") {
                    coordinator.showDashboardWindow()
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.06) {
                        coordinator.openSettings(tab: .general)
                    }
                }
                .keyboardShortcut(",", modifiers: .command)
            }
        }

        MenuBarExtra {
            MenuBarPopoverView(engine: coordinator.engine, coordinator: coordinator)
        } label: {
            Image(nsImage: SightlineMenuBarIcon.image(
                isTracking: coordinator.isTrackingActive,
                isAIShare: coordinator.isAIShareActive
            ))
        }
        .menuBarExtraStyle(.window)
    }
}

/// Handles Dock icon clicks cleanly when the main control window has tucked into the menu bar.
final class SightlineAppDelegate: NSObject, NSApplicationDelegate {
    var onReopenRequested: (() -> Void)?

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            onReopenRequested?()
        }
        return true
    }
}

@MainActor
final class AppCoordinator: ObservableObject {
    let engine = SightlineEngine()
    let permissions = PermissionsManager()

    @Published var isTrackingActive: Bool = false
    @Published var isAIShareActive: Bool = false
    @Published private(set) var isCalibrationPresented: Bool = false
    @Published var isOnboardingRequired: Bool = false
    @Published var isSettingsPresented: Bool = false
    @Published var settingsTab: SightlineSettingsTab = .general

    private let hudController = GazeOverlayHUDController()
    private let calibrationController = CalibrationOverlayController()
    private var cancellables = Set<AnyCancellable>()
    private var hasHandledInitialLaunch = false
    private weak var dashboardWindow: NSWindow?
    private var openWindowHandler: (() -> Void)?

    init() {
        engine.$isTracking
            .receive(on: RunLoop.main)
            .assign(to: &$isTrackingActive)

        engine.$isSkydiveModeEnabled
            .receive(on: RunLoop.main)
            .assign(to: &$isAIShareActive)

        Publishers.CombineLatest3(engine.$isTracking, engine.$isOverlayVisible, engine.$isSkydiveModeEnabled)
            .receive(on: RunLoop.main)
            .sink { [weak self] _, visible, _ in
                guard let self, !self.isCalibrationPresented else { return }
                self.hudController.updateVisibility(engine: self.engine, visible: visible)
            }
            .store(in: &cancellables)

        Publishers.CombineLatest(permissions.$accessibilityGranted, permissions.$screenRecordingGranted)
            .receive(on: RunLoop.main)
            .sink { [weak self] _, _ in
                self?.engine.syncPermissionsAndOptionalServices()
            }
            .store(in: &cancellables)

        // Keep display bounds & floating HUD / Calibration overlay pixel-accurate on monitor hot-plug or scaling change.
        NotificationCenter.default.publisher(for: NSApplication.didChangeScreenParametersNotification)
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in
                guard let self else { return }
                self.engine.refreshDisplayMetrics()
                if self.isCalibrationPresented {
                    self.calibrationController.updateFrameForDisplayChange(engine: self.engine)
                } else {
                    self.hudController.updateVisibility(engine: self.engine, visible: self.engine.isOverlayVisible)
                }
            }
            .store(in: &cancellables)

        // Ensure clean camera, event-tap, ScreenCaptureKit, WebSocket, and calibration disk flush on Cmd+Q or logout.
        // CRITICAL: Do NOT chain `.receive(on: RunLoop.main)` here! AppKit posts willTerminateNotification
        // synchronously on the main thread and exits immediately after, before any next-tick RunLoop dispatch runs.
        NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)
            .sink { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self else { return }
                    self.hudController.close()
                    self.calibrationController.close()
                    self.engine.stopTracking()
                    self.engine.streamServer.stop()
                    self.engine.calibrator.flushPendingDiskIO()
                }
            }
            .store(in: &cancellables)
    }

    // MARK: - Window Registration & Launch Orchestration

    func registerDashboardWindow(_ window: NSWindow?) {
        guard let window else { return }
        dashboardWindow = window
    }

    func registerOpenWindowAction(_ action: @escaping () -> Void) {
        openWindowHandler = action
    }

    /// Always begins Sightline with calibration as soon as Camera permission is ready.
    /// If Camera permission is not yet granted, the main window cleanly presents OnboardingPermissionsView
    /// so macOS's Camera permission prompt is never obscured by a full-screen overlay.
    func handleAppLaunchIfNeeded() {
        guard !hasHandledInitialLaunch else { return }
        hasHandledInitialLaunch = true
        permissions.refresh()

        guard permissions.cameraGranted else {
            isOnboardingRequired = true
            return
        }

        isOnboardingRequired = false
        DispatchQueue.main.async { [weak self] in
            self?.startCalibration(isAutoLaunch: true)
        }
    }

    func completeOnboardingAndCalibrate() {
        permissions.refresh()
        if permissions.cameraGranted {
            isOnboardingRequired = false
            startCalibration(isAutoLaunch: true)
        } else {
            permissions.requestCamera { [weak self] in
                guard let self else { return }
                self.isOnboardingRequired = false
                self.startCalibration(isAutoLaunch: true)
            }
        }
    }

    private func resolvedDashboardWindow() -> NSWindow? {
        if let dashboardWindow { return dashboardWindow }
        let found = NSApp.windows.first { win in
            win.title == "Sightline" && !(win is NSPanel)
        }
        if let found { dashboardWindow = found }
        return found
    }

    func showDashboardWindow(openWindow: OpenWindowAction? = nil) {
        NSApp.activate(ignoringOtherApps: true)
        if let openWindow {
            openWindow(id: "dashboard")
        } else if let openWindowHandler {
            openWindowHandler()
        }
        resolvedDashboardWindow()?.makeKeyAndOrderFront(nil)
    }

    func hideDashboardWindow() {
        isSettingsPresented = false
        resolvedDashboardWindow()?.orderOut(nil)
    }

    func openSettings(tab: SightlineSettingsTab = .general) {
        settingsTab = tab
        isSettingsPresented = true
    }

    // MARK: - Tracking & Calibration Flows

    func toggleTracking() {
        guard !isCalibrationPresented else { return }
        permissions.refresh()
        if engine.isTracking {
            engine.stopTracking()
        } else if permissions.cameraGranted {
            engine.startTracking()
        } else {
            permissions.requestCamera { [weak self] in
                self?.engine.startTracking()
            }
        }
    }

    func startCalibration(precision: Bool? = nil, isAutoLaunch: Bool = false) {
        guard !isCalibrationPresented else { return }
        let usePrecision = precision ?? engine.preferPrecisionCalibration
        if let precision {
            engine.preferPrecisionCalibration = precision
        }
        let mode: CalibrationSessionMode = usePrecision ? .precisionCalibration : .quickCalibration
        permissions.refresh()
        // Request macOS Camera TCC permission BEFORE showing the `.screenSaver`-level overlay
        // so the system permission dialog is never hidden behind our full-screen calibration window!
        if !permissions.cameraGranted {
            permissions.requestCamera { [weak self] in
                self?.presentCalibrationOverlay(mode: mode, isAutoLaunch: isAutoLaunch)
            }
            return
        }
        presentCalibrationOverlay(mode: mode, isAutoLaunch: isAutoLaunch)
    }

    func startVerification() {
        guard !isCalibrationPresented else { return }
        permissions.refresh()
        if !permissions.cameraGranted {
            permissions.requestCamera { [weak self] in
                self?.presentCalibrationOverlay(mode: .accuracyVerification, isAutoLaunch: false)
            }
            return
        }
        presentCalibrationOverlay(mode: .accuracyVerification, isAutoLaunch: false)
    }

    func relaunchApp() {
        engine.stopTracking()
        engine.streamServer.stop()
        engine.calibrator.flushPendingDiskIO()
        permissions.relaunchApp()
    }

    func quitApp() {
        hudController.close()
        calibrationController.close()
        engine.stopTracking()
        engine.streamServer.stop()
        engine.calibrator.flushPendingDiskIO()
        NSApp.terminate(nil)
    }

    private func presentCalibrationOverlay(mode: CalibrationSessionMode, isAutoLaunch: Bool) {
        guard !isCalibrationPresented else { return }
        engine.refreshDisplayMetrics()
        isSettingsPresented = false
        isCalibrationPresented = true
        hudController.close()
        // Hide the main window behind the full-screen calibration overlay so completing into
        // the menu bar never flashes the dashboard window underneath.
        resolvedDashboardWindow()?.orderOut(nil)
        calibrationController.present(
            engine: engine,
            mode: mode,
            isAutoLaunch: isAutoLaunch
        ) { [weak self] outcome in
            guard let self else { return }
            self.isCalibrationPresented = false
            self.handleCalibrationDismiss(outcome)
        }
    }

    private func handleCalibrationDismiss(_ outcome: CalibrationDismissOutcome) {
        switch outcome {
        case .completedHideToMenuBar:
            if !engine.isTracking {
                engine.startTracking()
            }
            if !engine.isOverlayVisible {
                engine.isOverlayVisible = true
            }
            hudController.updateVisibility(engine: engine, visible: engine.isOverlayVisible)
            hideDashboardWindow()

        case .completedOpenControls:
            if !engine.isTracking {
                engine.startTracking()
            }
            hudController.updateVisibility(engine: engine, visible: engine.isOverlayVisible)
            showDashboardWindow()

        case .skippedUsePrevious:
            if !engine.isTracking {
                engine.startTracking()
            }
            hudController.updateVisibility(engine: engine, visible: engine.isOverlayVisible)
            showDashboardWindow()

        case .cancelled:
            hudController.updateVisibility(engine: engine, visible: engine.isOverlayVisible)
            showDashboardWindow()
        }
    }
}
