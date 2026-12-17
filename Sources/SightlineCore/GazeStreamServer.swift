import Foundation
import Network
import CoreGraphics

/// Localhost-only WebSocket server (ws://127.0.0.1:18421) streaming live fused gaze,
/// uncertainty ellipse, head pose, and Bayesian-matched UI element JSON at tracking rate.
public final class GazeStreamServer: @unchecked Sendable {
    public struct StreamPayload: Codable, Sendable {
        public let timestamp: TimeInterval
        public let isCalibrated: Bool
        public let isFaceDetected: Bool
        public let motionState: String
        public let rawX: Double
        public let rawY: Double
        public let fusedX: Double
        public let fusedY: Double
        public let sigmaX: Double
        public let sigmaY: Double
        public let viewingDistanceCM: Double
        public let headYawRad: Double
        public let headPitchRad: Double
        public let headRollRad: Double
        public let snapConfidence: Double
        public let snappedTarget: StreamTarget?
        public let dwellSeconds: Double?
        public let previousTarget: StreamTarget?
        public let pinnedTarget: StreamTarget?
        public let skydiveModeEnabled: Bool?
    }

    public struct StreamTarget: Codable, Sendable {
        public let appName: String
        public let kind: String
        public let role: String
        public let title: String
        public let x: Double
        public let y: Double
        public let width: Double
        public let height: Double
    }

    private final class ClientEntry: @unchecked Sendable {
        let connection: NWConnection
        var isReady: Bool = false
        var inFlightSends: Int = 0

        init(connection: NWConnection) {
            self.connection = connection
        }
    }

    private let queue = DispatchQueue(label: "com.sightline.ws", qos: .utility)
    private let lock = NSLock()
    private let encoderLock = NSLock()
    private let encoder = JSONEncoder()
    private var listener: NWListener?
    private var isDesiredRunning = false
    private var cancellingListenerID: ObjectIdentifier?
    private var cancellingWasFailure = false
    private var consecutiveBindFailures = 0
    private let maxFailedBindAttempts = 3
    private var retryWorkItem: DispatchWorkItem?
    private var connections: [ObjectIdentifier: ClientEntry] = [:]
    private let maxInFlightPerClient = 2
    public let port: UInt16

    public var connectedClientCount: Int {
        lock.withLock { connections.values.reduce(0) { $0 + ($1.isReady ? 1 : 0) } }
    }

    /// Diagnostic counter tracking bind attempts for tests & telemetry.
    internal var bindFailureCount: Int {
        lock.withLock { consecutiveBindFailures }
    }

    public init(port: UInt16 = 18421) {
        self.port = port
    }

    deinit {
        let (existingListener, conns, pendingRetry) = lock.withLock { () -> (NWListener?, [NWConnection], DispatchWorkItem?) in
            isDesiredRunning = false
            cancellingListenerID = nil
            cancellingWasFailure = false
            let retry = retryWorkItem
            retryWorkItem = nil
            let l = listener
            listener = nil
            let all = connections.values.map(\.connection)
            connections.removeAll()
            return (l, all, retry)
        }
        pendingRetry?.cancel()
        existingListener?.cancel()
        for c in conns { c.cancel() }
    }

    public func start() {
        let pendingRetry: DispatchWorkItem? = lock.withLock {
            isDesiredRunning = true
            consecutiveBindFailures = 0
            cancellingWasFailure = false
            let r = retryWorkItem
            retryWorkItem = nil
            return r
        }
        pendingRetry?.cancel()
        queue.async { [weak self] in
            self?.startListenerOnQueueIfNeeded()
        }
    }

    public func stop() {
        // Synchronously clear and cancel active connections so UI `connectedClientCount` drops to 0
        // immediately, while coordinating NWListener cancellation asynchronously on `queue` to avoid
        // EADDRINUSE races when start() is called right after stop().
        let (conns, pendingRetry): ([NWConnection], DispatchWorkItem?) = lock.withLock {
            isDesiredRunning = false
            consecutiveBindFailures = 0
            let r = retryWorkItem
            retryWorkItem = nil
            let all = connections.values.map(\.connection)
            connections.removeAll()
            return (all, r)
        }
        pendingRetry?.cancel()
        for c in conns { c.cancel() }

        queue.async { [weak self] in
            guard let self else { return }
            let toCancel: NWListener? = self.lock.withLock {
                guard !self.isDesiredRunning, let l = self.listener else { return nil }
                self.listener = nil
                self.cancellingListenerID = ObjectIdentifier(l)
                self.cancellingWasFailure = false
                return l
            }
            toCancel?.cancel()
        }
    }

    private func startListenerOnQueueIfNeeded() {
        let shouldStart: Bool = lock.withLock {
            isDesiredRunning && listener == nil && cancellingListenerID == nil
        }
        guard shouldStart else { return }

        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        let wsOptions = NWProtocolWebSocket.Options()
        wsOptions.autoReplyPing = true
        wsOptions.maximumMessageSize = 64 * 1024
        params.defaultProtocolStack.applicationProtocols.insert(wsOptions, at: 0)

        // Bind strictly to loopback 127.0.0.1 for privacy.
        guard let nwPort = NWEndpoint.Port(rawValue: self.port) else { return }
        params.requiredLocalEndpoint = NWEndpoint.hostPort(
            host: NWEndpoint.Host("127.0.0.1"),
            port: nwPort
        )

        guard let newListener = try? NWListener(using: params) else { return }
        let listenerID = ObjectIdentifier(newListener)
        newListener.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            switch state {
            case .ready:
                self.lock.withLock {
                    if let cur = self.listener, ObjectIdentifier(cur) == listenerID {
                        self.consecutiveBindFailures = 0
                    }
                }
            case .failed:
                let toCancel: NWListener? = self.lock.withLock {
                    guard let cur = self.listener, ObjectIdentifier(cur) == listenerID else {
                        return nil
                    }
                    self.listener = nil
                    self.cancellingListenerID = listenerID
                    self.cancellingWasFailure = true
                    self.consecutiveBindFailures += 1
                    return cur
                }
                toCancel?.cancel()
            case .cancelled:
                let action: (restartNow: Bool, retryDelay: TimeInterval?) = self.lock.withLock {
                    if let cur = self.listener, ObjectIdentifier(cur) == listenerID {
                        self.listener = nil
                    }
                    let wasActiveCancel = (self.cancellingListenerID == listenerID)
                    let wasFailure = wasActiveCancel && self.cancellingWasFailure
                    if wasActiveCancel {
                        self.cancellingListenerID = nil
                        self.cancellingWasFailure = false
                    }
                    guard self.isDesiredRunning, self.listener == nil, self.cancellingListenerID == nil else {
                        return (false, nil)
                    }
                    if !wasFailure {
                        // Intentional stop() -> start() finished releasing old socket: bind immediately.
                        return (true, nil)
                    }
                    // Bind failure (e.g., EADDRINUSE from another process): capped exponential backoff
                    // (0.5s, 1.0s, 2.0s) then stop retrying until the next explicit start() — zero busy spin!
                    guard self.consecutiveBindFailures <= self.maxFailedBindAttempts else {
                        return (false, nil)
                    }
                    let delay = 0.5 * pow(2.0, Double(max(0, self.consecutiveBindFailures - 1)))
                    return (false, delay)
                }
                if action.restartNow {
                    self.startListenerOnQueueIfNeeded()
                } else if let delay = action.retryDelay {
                    let work = DispatchWorkItem { [weak self] in
                        guard let self else { return }
                        self.lock.withLock { self.retryWorkItem = nil }
                        self.startListenerOnQueueIfNeeded()
                    }
                    let oldRetry: DispatchWorkItem? = self.lock.withLock {
                        guard self.isDesiredRunning else { return nil }
                        let prev = self.retryWorkItem
                        self.retryWorkItem = work
                        return prev
                    }
                    oldRetry?.cancel()
                    let shouldSchedule = self.lock.withLock { self.isDesiredRunning && self.retryWorkItem === work }
                    if shouldSchedule {
                        self.queue.asyncAfter(deadline: .now() + delay, execute: work)
                    }
                }
            default:
                break
            }
        }
        newListener.newConnectionHandler = { [weak self] conn in
            self?.accept(conn, fromListenerID: listenerID)
        }
        let installed: Bool = lock.withLock {
            guard isDesiredRunning && listener == nil && cancellingListenerID == nil else {
                return false
            }
            self.listener = newListener
            return true
        }
        guard installed else {
            newListener.cancel()
            return
        }
        newListener.start(queue: queue)
    }

    public func broadcast(snapshot: TelemetrySnapshot, skydiveModeEnabled: Bool = false) {
        let hasReadyClient = lock.withLock {
            connections.values.contains { $0.isReady && $0.inFlightSends < maxInFlightPerClient }
        }
        guard hasReadyClient else { return }

        let finite: (Double) -> Double = { $0.isFinite ? $0 : 0.0 }
        let encodeTarget: (ScreenTarget) -> StreamTarget = { t in
            StreamTarget(
                appName: t.appName,
                kind: t.kind.rawValue,
                role: t.role,
                title: t.title,
                x: finite(Double(t.frame.origin.x)),
                y: finite(Double(t.frame.origin.y)),
                width: finite(Double(t.frame.size.width)),
                height: finite(Double(t.frame.size.height))
            )
        }
        let target = snapshot.fused.snappedTarget.map(encodeTarget)
        let prevTarget = snapshot.agentContext.previousFixation?.target.map(encodeTarget)
        let pinnedTarget = snapshot.agentContext.pinnedFixation?.target.map(encodeTarget)
        let liveDwell = snapshot.agentContext.currentFixation.map { finite($0.dwellSeconds) }
        let payload = StreamPayload(
            timestamp: finite(snapshot.fused.timestamp),
            isCalibrated: snapshot.fused.isCalibrated,
            isFaceDetected: snapshot.isFaceDetected,
            motionState: snapshot.fused.motionState.rawValue,
            rawX: finite(Double(snapshot.fused.filteredRawPoint.x)),
            rawY: finite(Double(snapshot.fused.filteredRawPoint.y)),
            fusedX: finite(Double(snapshot.fused.fusedPoint.x)),
            fusedY: finite(Double(snapshot.fused.fusedPoint.y)),
            sigmaX: finite(snapshot.fused.sigmaX),
            sigmaY: finite(snapshot.fused.sigmaY),
            viewingDistanceCM: finite(snapshot.viewingDistanceCM),
            headYawRad: finite(snapshot.headPose.yaw),
            headPitchRad: finite(snapshot.headPose.pitch),
            headRollRad: finite(snapshot.headPose.roll),
            snapConfidence: finite(snapshot.fused.snapConfidence),
            snappedTarget: target,
            dwellSeconds: liveDwell,
            previousTarget: prevTarget,
            pinnedTarget: pinnedTarget,
            skydiveModeEnabled: skydiveModeEnabled
        )
        guard let data = encoderLock.withLock({ try? encoder.encode(payload) }) else { return }

        // Atomically select ready connections under backpressure limit and reserve send slots.
        let targets: [(ObjectIdentifier, NWConnection)] = lock.withLock {
            var out: [(ObjectIdentifier, NWConnection)] = []
            for (id, entry) in connections where entry.isReady && entry.inFlightSends < maxInFlightPerClient {
                entry.inFlightSends += 1
                out.append((id, entry.connection))
            }
            return out
        }
        guard !targets.isEmpty else { return }

        let meta = NWProtocolWebSocket.Metadata(opcode: .text)
        let ctx = NWConnection.ContentContext(identifier: "gaze", metadata: [meta])

        for (id, conn) in targets {
            conn.send(content: data, contentContext: ctx, isComplete: true, completion: .contentProcessed { [weak self] error in
                guard let self else { return }
                let shouldCancel: Bool = self.lock.withLock {
                    guard let entry = self.connections[id] else { return false }
                    entry.inFlightSends = max(0, entry.inFlightSends - 1)
                    if error != nil {
                        self.connections.removeValue(forKey: id)
                        return true
                    }
                    return false
                }
                if shouldCancel {
                    conn.cancel()
                }
            })
        }
    }

    private func accept(_ conn: NWConnection, fromListenerID listenerID: ObjectIdentifier) {
        let id = ObjectIdentifier(conn)
        let accepted: Bool = lock.withLock {
            guard isDesiredRunning,
                  let cur = listener,
                  ObjectIdentifier(cur) == listenerID else {
                return false
            }
            connections[id] = ClientEntry(connection: conn)
            return true
        }
        guard accepted else {
            conn.cancel()
            return
        }
        conn.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            switch state {
            case .ready:
                self.lock.withLock {
                    guard self.isDesiredRunning else { return }
                    self.connections[id]?.isReady = true
                }
            case .failed, .cancelled:
                self.lock.withLock { _ = self.connections.removeValue(forKey: id) }
            default:
                break
            }
        }
        conn.start(queue: queue)
        receiveLoop(conn)
    }

    private func receiveLoop(_ conn: NWConnection) {
        conn.receiveMessage { [weak self] _, context, _, error in
            if error != nil {
                conn.cancel()
                return
            }
            if let wsMeta = context?.protocolMetadata(definition: NWProtocolWebSocket.definition) as? NWProtocolWebSocket.Metadata,
               wsMeta.opcode == .close {
                conn.cancel()
                return
            }
            if context?.isFinal == true {
                conn.cancel()
                return
            }
            self?.receiveLoop(conn)
        }
    }
}
