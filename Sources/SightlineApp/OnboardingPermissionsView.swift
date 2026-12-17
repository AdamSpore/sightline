import SwiftUI
import SightlineCore

/// Welcoming first-launch permissions setup view shown whenever Camera access is missing.
/// Guides the user cleanly through macOS permissions without blocking system dialogs,
/// then transitions straight into calibration.
struct OnboardingPermissionsView: View {
    @ObservedObject var permissions: PermissionsManager
    let onContinueToCalibration: () -> Void
    let onRelaunchApp: () -> Void

    var body: some View {
        VStack(spacing: 20) {
            Spacer(minLength: 6)

            // Hero welcome emblem & title
            VStack(spacing: 10) {
                ZStack {
                    Circle()
                        .fill(SightlineTheme.handsFreeAccent.opacity(0.14))
                        .frame(width: 78, height: 78)
                        .blur(radius: 10)
                    SightlineBrandEmblem(
                        accent: SightlineTheme.handsFreeAccent,
                        isActive: true,
                        size: 58
                    )
                }

                Text("Welcome to Sightline")
                    .font(.system(size: 22, weight: .bold, design: .rounded))

                Text("Control your Mac or share your gaze with AI using just your built-in webcam.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 320)
            }

            // Clean 1-2-3 macOS permission rows
            SightlineCard(padding: 0) {
                VStack(spacing: 0) {
                    permissionRow(
                        icon: "camera.fill",
                        title: "Camera",
                        badge: "Required",
                        description: "Sees where your eyes look. Never recorded or uploaded.",
                        granted: permissions.cameraGranted,
                        actionTitle: "Allow",
                        action: {
                            permissions.requestCamera()
                        }
                    )

                    Divider().padding(.leading, 50)

                    permissionRow(
                        icon: "hand.point.up.left.fill",
                        title: "Accessibility",
                        badge: "Recommended",
                        description: "Locks onto buttons & text and enables eye clicking.",
                        granted: permissions.accessibilityGranted,
                        actionTitle: "Enable",
                        action: permissions.requestAccessibility
                    )

                    Divider().padding(.leading, 50)

                    permissionRow(
                        icon: "macwindow",
                        title: "Screen Access",
                        badge: "Optional",
                        description: "Improves precision using what's on your screen.",
                        granted: permissions.screenRecordingGranted,
                        actionTitle: "Enable",
                        action: permissions.requestScreenRecording
                    )
                }
            }

            if !permissions.accessibilityGranted || !permissions.screenRecordingGranted {
                HStack(spacing: 8) {
                    Image(systemName: "info.circle")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text("If you just enabled Accessibility or Screen Access in System Settings, relaunch Sightline to apply.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Spacer(minLength: 4)
                    Button("Relaunch") {
                        onRelaunchApp()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 8)
                .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            }

            // Primary CTA straight to calibration
            VStack(spacing: 10) {
                Button {
                    if permissions.cameraGranted {
                        onContinueToCalibration()
                    } else {
                        permissions.requestCamera {
                            onContinueToCalibration()
                        }
                    }
                } label: {
                    HStack(spacing: 8) {
                        Text(permissions.cameraGranted ? "Continue to Calibration" : "Allow Camera & Calibrate")
                            .font(.system(size: 14, weight: .semibold, design: .rounded))
                        Image(systemName: "arrow.right")
                            .font(.system(size: 12, weight: .bold))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 7)
                }
                .buttonStyle(.borderedProminent)
                .tint(SightlineTheme.handsFreeAccent)
                .controlSize(.large)
                .keyboardShortcut(.defaultAction)

                HStack(spacing: 5) {
                    Image(systemName: "lock.shield.fill")
                        .font(.caption2)
                        .foregroundStyle(SightlineTheme.successMint)
                    Text("100% local on-device processing. Nothing leaves your Mac.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }

            Spacer(minLength: 4)
        }
        .padding(.horizontal, 22)
        .padding(.vertical, 16)
        .onAppear { permissions.refresh() }
    }

    private func permissionRow(
        icon: String,
        title: String,
        badge: String,
        description: String,
        granted: Bool,
        actionTitle: String,
        action: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 12) {
            ZStack {
                RoundedRectangle(cornerRadius: 9, style: .continuous)
                    .fill((granted ? SightlineTheme.successMint : SightlineTheme.handsFreeAccent).opacity(0.14))
                    .frame(width: 32, height: 32)
                Image(systemName: granted ? "checkmark" : icon)
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(granted ? SightlineTheme.successMint : SightlineTheme.handsFreeAccent)
            }

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(title)
                        .font(.system(size: 13, weight: .semibold))
                    Text(granted ? "Enabled" : badge)
                        .font(.system(size: 10, weight: .semibold, design: .rounded))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 1.5)
                        .background(
                            (granted ? SightlineTheme.successMint : Color.primary).opacity(granted ? 0.16 : 0.06),
                            in: Capsule()
                        )
                        .foregroundStyle(granted ? SightlineTheme.successMint : .secondary)
                }
                Text(description)
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Spacer(minLength: 8)

            if !granted {
                Button(actionTitle, action: action)
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
    }
}
