import SwiftUI
import AppKit
import Combine
import SightlineCore

@main
struct SightlineApp: App {
    @StateObject private var coordinator = AppCoordinator()

    var body: some Scene {
        Window("Sightline", id: "dashboard") {
            ControlDashboardView(
                engine: coordinator.engine,
                permissions: coordinator.permissions,
                isCalibrationPresented: coordinator.isCalibrationPresented,
                onStartCalibration: { coordinator.startCalibration() },
                onStartVerification: { coordinator.startVerification() }
            )
        }
        .defaultSize(width: 520, height: 690)

        MenuBarExtra {
            MenuBarMenuView(engine: coordinator.engine, coordinator: coordinator)
        } label: {
            Image(systemName: coordinator.isTrackingActive ? "eye.circle.fill" : "eye.circle")
        }
    }
}

private struct MenuBarMenuView: View {
    @ObservedObject var engine: SightlineEngine
    @ObservedObject var coordinator: AppCoordinator
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Button(engine.isTracking ? "Stop Eye Tracking" : "Start Eye Tracking") {
            coordinator.toggleTracking()
        }
        .disabled(coordinator.isCalibrationPresented)
        Button("Calibrate (15s)…") {
            coordinator.startCalibration()
        }
        .disabled(coordinator.isCalibrationPresented)
        Button("Verify Accuracy…") {
            coordinator.startVerification()
        }
        .disabled(coordinator.isCalibrationPresented || !engine.telemetry.fused.isCalibrated)
        Button("Recenter Drift at Cursor (⌥R)") {
            _ = engine.recenterDriftAtCurrentCursor()
        }
        .disabled(!engine.isTracking || !engine.telemetry.fused.isCalibrated)

        Divider()

        Toggle("Skydive Mode (Share Eyes with AI)", isOn: $engine.isSkydiveModeEnabled)
        Button(engine.telemetry.agentContext.pinnedFixation != nil ? "Unpin Eye Target (⌥G)" : "Pin Eye Target for Skydive (⌥G)") {
            _ = engine.togglePinnedGaze()
        }
        .disabled(!engine.isTracking || !engine.isSkydiveModeEnabled)
        Button("Copy Skydive Custom Instructions") {
            let pb = NSPasteboard.general
            pb.clearContents()
            pb.setString(AgentGazeContext.skydiveCustomInstructions, forType: .string)
            engine.notifyUser("Copied! Paste into ChatGPT → Skydive Settings → Custom Instructions")
        }

        Divider()

        Toggle("Floating Accessibility Focus Ring", isOn: $engine.isOverlayVisible)
        Toggle("Show All Detected UI Elements", isOn: $engine.showAccessibilityElementMap)
        Toggle("Screen-Content Fusion", isOn: $engine.isScreenFusionEnabled)
        Toggle("Pre-Click Self-Calibration", isOn: $engine.isImplicitCalibrationEnabled)
        Toggle("Option+Space Click Element", isOn: $engine.isOptionSpaceClickEnabled)
        Toggle("Option+Tab Cycle Candidates", isOn: $engine.isCandidateCycleEnabled)
        Toggle("Dwell-to-Click (0.9s)", isOn: $engine.isDwellClickEnabled)
        Toggle("Double-Option Cursor Warp", isOn: $engine.isGazeWarpEnabled)

        Divider()

        Button("Open Sightline Dashboard") {
            NSApp.activate(ignoringOtherApps: true)
            openWindow(id: "dashboard")
        }
        Button("Quit Sightline") {
            engine.stopTracking()
            engine.streamServer.stop()
            engine.calibrator.flushPendingDiskIO()
            NSApp.terminate(nil)
        }
        .keyboardShortcut("q")
    }
}

@MainActor
final class AppCoordinator: ObservableObject {
    let engine = SightlineEngine()
    let permissions = PermissionsManager()
    @Published var isTrackingActive: Bool = false
    @Published private(set) var isCalibrationPresented: Bool = false

    private let hudController = GazeOverlayHUDController()
    private let calibrationController = CalibrationOverlayController()
    private var cancellables = Set<AnyCancellable>()

    init() {
        engine.$isTracking
            .receive(on: RunLoop.main)
            .assign(to: &$isTrackingActive)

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

    func startCalibration() {
        guard !isCalibrationPresented else { return }
        permissions.refresh()
        // Request macOS Camera TCC permission BEFORE showing the `.screenSaver`-level overlay
        // so the system permission dialog is never hidden behind our full-screen calibration window!
        if !permissions.cameraGranted {
            permissions.requestCamera { [weak self] in
                self?.presentCalibrationOverlay(mode: .fullCalibration)
            }
            return
        }
        presentCalibrationOverlay(mode: .fullCalibration)
    }

    func startVerification() {
        guard !isCalibrationPresented else { return }
        permissions.refresh()
        if !permissions.cameraGranted {
            permissions.requestCamera { [weak self] in
                self?.presentCalibrationOverlay(mode: .accuracyVerification)
            }
            return
        }
        presentCalibrationOverlay(mode: .accuracyVerification)
    }

    private func presentCalibrationOverlay(mode: CalibrationSessionMode) {
        guard !isCalibrationPresented else { return }
        engine.refreshDisplayMetrics()
        isCalibrationPresented = true
        hudController.close()
        calibrationController.present(engine: engine, mode: mode) { [weak self] in
            guard let self else { return }
            self.isCalibrationPresented = false
            self.hudController.updateVisibility(engine: self.engine, visible: self.engine.isOverlayVisible)
        }
    }
}
