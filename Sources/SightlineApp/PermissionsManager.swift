import Foundation
import AVFoundation
import AppKit
import Combine
import SightlineCore

@MainActor
final class PermissionsManager: ObservableObject {
    @Published var cameraGranted: Bool = false
    @Published var accessibilityGranted: Bool = false
    @Published var screenRecordingGranted: Bool = false

    private var cancellables = Set<AnyCancellable>()
    private var pollTask: Task<Void, Never>?

    init() {
        refresh()

        // Automatically re-check permissions whenever the user returns from System Settings.
        NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in
                self?.refresh()
            }
            .store(in: &cancellables)

        updatePollingTask()
    }

    deinit {
        pollTask?.cancel()
    }

    func refresh() {
        let cam = AVCaptureDevice.authorizationStatus(for: .video) == .authorized
        let ax = AccessibilityScanner.isTrusted(prompt: false)
        let sck = ScreenSaliencyAnalyzer.hasPermission()

        if cameraGranted != cam { cameraGranted = cam }
        if accessibilityGranted != ax { accessibilityGranted = ax }
        if screenRecordingGranted != sck { screenRecordingGranted = sck }

        updatePollingTask()
    }

    private func updatePollingTask() {
        let allGranted = cameraGranted && accessibilityGranted && screenRecordingGranted
        if allGranted {
            pollTask?.cancel()
            pollTask = nil
        } else if pollTask == nil {
            // Lightly poll every 1.5s while waiting on a permission toggle in System Settings.
            pollTask = Task { @MainActor [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(nanoseconds: 1_500_000_000)
                    guard !Task.isCancelled, let self else { break }
                    self.refresh()
                }
            }
        }
    }

    func requestCamera(onGranted: (@MainActor @Sendable () -> Void)? = nil) {
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        if status == .authorized {
            refresh()
            onGranted?()
        } else if status == .notDetermined {
            Task { @MainActor [weak self] in
                let granted = await AVCaptureDevice.requestAccess(for: .video)
                self?.refresh()
                if granted {
                    onGranted?()
                }
            }
        } else {
            openSystemSettings("x-apple.systempreferences:com.apple.preference.security?Privacy_Camera")
        }
    }

    func requestAccessibility() {
        _ = AccessibilityScanner.isTrusted(prompt: true)
        openSystemSettings("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) { [weak self] in
            self?.refresh()
        }
    }

    func requestScreenRecording() {
        ScreenSaliencyAnalyzer.requestPermission()
        openSystemSettings("x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) { [weak self] in
            self?.refresh()
        }
    }

    /// Cleanly relaunches the app bundle (or executable under `swift run`) AFTER the current process exits
    /// so macOS picks up newly granted permissions without two overlapping instances competing for resources.
    func relaunchApp() {
        let bundleURL = Bundle.main.bundleURL
        let pid = ProcessInfo.processInfo.processIdentifier
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/sh")
        if bundleURL.pathExtension == "app" {
            task.arguments = [
                "-c",
                "while kill -0 \"$1\" 2>/dev/null; do sleep 0.05; done; /usr/bin/open -n \"$2\"",
                "_", "\(pid)", bundleURL.path
            ]
        } else if let execPath = Bundle.main.executableURL?.path {
            task.arguments = [
                "-c",
                "while kill -0 \"$1\" 2>/dev/null; do sleep 0.05; done; \"$2\" >/dev/null 2>&1 &",
                "_", "\(pid)", execPath
            ]
        } else {
            return
        }
        try? task.run()
        NSApp.terminate(nil)
    }

    private func openSystemSettings(_ urlString: String) {
        if let url = URL(string: urlString) {
            NSWorkspace.shared.open(url)
        }
    }
}
