import Darwin
import Foundation
import SharedSpeech
import SkyfallVoice
import Testing
@testable import SkyfallSession

// ---------------------------------------------------------------------------
// Fake model-service on a real Unix socket in a temporary folder.
// Speaks the line-delimited JSON + raw Float32 PCM protocol of ServiceTranscriber.
// ---------------------------------------------------------------------------

private final class FakeModelService: @unchecked Sendable {
    enum Mode: Sendable {
        case reply(String, delayMs: UInt32 = 0)
        case hang
        case dropAfterRequest
    }

    let folder: URL
    private let socketPath: String
    private let lock = NSLock()
    private var listenFD: Int32 = -1
    private var mode: Mode
    private var running = false
    private(set) var requestsHandled = 0
    private var acceptThread: Thread?

    init(mode: Mode) throws {
        // Keep the socket path short to stay well under sun_path's 104-byte limit.
        let id = String(UUID().uuidString.prefix(8)).lowercased()
        folder = URL(fileURLWithPath: "/tmp/sf-ss-\(id)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        socketPath = folder.appendingPathComponent("service.sock").path
        self.mode = mode
    }

    func setMode(_ newMode: Mode) {
        lock.withLock { mode = newMode }
    }

    func currentRequestCount() -> Int {
        lock.withLock { requestsHandled }
    }

    func start() throws {
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let fits = withUnsafeMutableBytes(of: &addr.sun_path) { buf in
            guard socketPath.utf8.count < buf.count else { return false }
            buf.copyBytes(from: socketPath.utf8)
            return true
        }
        guard fits else { throw NSError(domain: "FakeModelService", code: 1) }

        unlink(socketPath)
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw NSError(domain: "FakeModelService", code: 2) }
        var yes: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
        let bound = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard bound == 0, listen(fd, 8) == 0 else {
            close(fd)
            throw NSError(domain: "FakeModelService", code: 3)
        }
        lock.withLock {
            listenFD = fd
            running = true
        }
        let thread = Thread { [weak self] in
            self?.acceptLoop(fd: fd)
        }
        acceptThread = thread
        thread.start()
    }

    func stop() {
        let fd = lock.withLock { () -> Int32 in
            running = false
            let current = listenFD
            listenFD = -1
            return current
        }
        if fd >= 0 { close(fd) }
        unlink(socketPath)
    }

    func cleanup() {
        stop()
        try? FileManager.default.removeItem(at: folder)
    }

    private func acceptLoop(fd: Int32) {
        while lock.withLock({ running }) {
            let client = accept(fd, nil, nil)
            if client < 0 {
                if !lock.withLock({ running }) { return }
                continue
            }
            var yes: Int32 = 1
            setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &yes, socklen_t(MemoryLayout<Int32>.size))
            Thread.detachNewThread { [weak self] in
                self?.handle(client: client)
            }
        }
    }

    private func handle(client: Int32) {
        defer { close(client) }
        guard let helloLine = readLine(from: client), !helloLine.isEmpty else { return }
        guard writeAll(#"{"type":"welcome"}"# + "\n", to: client) else { return }
        guard let reqLine = readLine(from: client),
              let reqData = reqLine.data(using: .utf8),
              let req = try? JSONSerialization.jsonObject(with: reqData) as? [String: Any],
              let sampleCount = req["samples"] as? Int
        else { return }
        guard discardExact(sampleCount * MemoryLayout<Float>.size, from: client) else { return }

        let currentMode = lock.withLock { () -> Mode in
            requestsHandled += 1
            return mode
        }

        switch currentMode {
        case .dropAfterRequest:
            return
        case .hang:
            var poll = pollfd(fd: client, events: Int16(POLLHUP | POLLERR), revents: 0)
            while lock.withLock({ running }) {
                let res = Darwin.poll(&poll, 1, 50)
                if res > 0 { return }
            }
        case let .reply(text, delayMs):
            if delayMs > 0 { usleep(delayMs * 1000) }
            let payload: [String: Any] = ["type": "transcript", "text": text, "complete": true]
            guard let json = try? JSONSerialization.data(withJSONObject: payload),
                  var line = String(data: json, encoding: .utf8)
            else { return }
            line.append("\n")
            _ = writeAll(line, to: client)
        }
    }

    private func readLine(from fd: Int32) -> String? {
        var bytes = [UInt8]()
        var ch: UInt8 = 0
        while true {
            let n = read(fd, &ch, 1)
            if n <= 0 { return nil }
            if ch == UInt8(ascii: "\n") { return String(bytes: bytes, encoding: .utf8) }
            bytes.append(ch)
        }
    }

    private func discardExact(_ count: Int, from fd: Int32) -> Bool {
        var remaining = count
        var buf = [UInt8](repeating: 0, count: 4096)
        while remaining > 0 {
            let want = min(remaining, buf.count)
            let n = read(fd, &buf, want)
            if n <= 0 { return false }
            remaining -= n
        }
        return true
    }

    private func writeAll(_ string: String, to fd: Int32) -> Bool {
        let data = Array(string.utf8)
        return data.withUnsafeBufferPointer { buf in
            var sent = 0
            while sent < buf.count {
                let n = write(fd, buf.baseAddress! + sent, buf.count - sent)
                if n <= 0 { return false }
                sent += n
            }
            return true
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal SegmentDetector: non-zero samples count as speech; silence closes.
// ---------------------------------------------------------------------------

private final class TestDetector: SegmentDetector {
    private var position = 0
    private var start: Int?
    private var buffer = [Float]()
    private var pending: [(start: Int, samples: [Float])] = []
    private var silentSamples = 0

    var hasSegment: Bool { !pending.isEmpty }
    var isSpeaking: Bool { start != nil }

    func accept(_ samples: [Float]) {
        let loud = samples.contains { abs($0) > 0.01 }
        if loud {
            if start == nil { start = position }
            buffer.append(contentsOf: samples)
            silentSamples = 0
        } else if let s = start {
            buffer.append(contentsOf: samples)
            silentSamples += samples.count
            if silentSamples >= 3200 {
                pending.append((start: s, samples: buffer))
                start = nil
                buffer.removeAll()
                silentSamples = 0
            }
        }
        position += samples.count
    }

    func popSegment() -> (start: Int, samples: [Float])? {
        pending.isEmpty ? nil : pending.removeFirst()
    }

    func flush() -> (start: Int, samples: [Float])? {
        guard let s = start, !buffer.isEmpty else { return nil }
        let seg = (start: s, samples: buffer)
        start = nil
        buffer.removeAll()
        silentSamples = 0
        return seg
    }

    func reset() {
        position = 0
        start = nil
        buffer.removeAll()
        pending.removeAll()
        silentSamples = 0
    }
}

private final class CountingTranscriber: SpeechTranscriber, @unchecked Sendable {
    let text: String
    init(text: String) { self.text = text }
    func transcribe(_ samples: [Float], language: String?) async throws -> Transcript {
        Transcript(text: text, model: "fallback")
    }
}

/// Like Skyfall's own engines, it finishes even when cancelled.
private struct SlowTranscriber: SpeechTranscriber {
    func transcribe(_ samples: [Float], language: String?) async throws -> Transcript {
        await Task.detached { try? await Task.sleep(for: .milliseconds(400)) }.value
        return Transcript(text: "slow")
    }
}

private final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    func increment() { lock.withLock { count += 1 } }
    var value: Int { lock.withLock { count } }
}

private let speechChunk = [Float](repeating: 0.5, count: 1600)
private let silenceChunk = [Float](repeating: 0, count: 1600)

@MainActor
private final class EventLog {
    var events: [VoicePipelineEvent] = []
    var finals: [String] {
        events.compactMap { if case .final(let text, _, _) = $0 { text } else { nil } }
    }
    var partials: [String] {
        events.compactMap { if case .partial(let text, _, _, _) = $0 { text } else { nil } }
    }
    var failures: [String] {
        events.compactMap { if case .failed(let message) = $0 { message } else { nil } }
    }
}

@MainActor
private func makeSession(
    serviceFolder: URL,
    serviceTimeout: TimeInterval = 5,
    fallback: @escaping @Sendable () throws -> any SpeechTranscriber
) -> (UnifiedVoiceSession, EventLog) {
    let engine = VoiceEngine(
        segmenter: SpeechSegmenter(detector: TestDetector()),
        serviceFolder: serviceFolder,
        serviceTimeout: serviceTimeout,
        fallback: fallback
    )
    let session = UnifiedVoiceSession(kind: .shared, serviceFolder: serviceFolder, serviceTimeout: serviceTimeout)
    let log = EventLog()
    session.setHandler { log.events.append($0) }
    session.start(engine: engine, silenceMs: 200, partialIntervalMs: 0)
    return (session, log)
}

@Suite(.serialized) struct SharedSpeechTests {
    @MainActor @Test("A: service running gives partials and finals without creating fallback")
    func serviceRunningUsesServiceOnly() async throws {
        let service = try FakeModelService(mode: .reply("open safari"))
        try service.start()
        defer { service.cleanup() }

        let fallbackCreated = Counter()
        let (session, log) = makeSession(serviceFolder: service.folder) {
            fallbackCreated.increment()
            return CountingTranscriber(text: "fallback text")
        }
        defer { session.stop() }

        // Enough speech to trigger a partial (> 8000 samples).
        for _ in 0..<6 { session.feeder.feed(speechChunk) }
        await session.feeder.drain()
        // Wait briefly for the async partial decode.
        try await Task.sleep(for: .milliseconds(250))
        // Close utterance.
        for _ in 0..<3 { session.feeder.feed(silenceChunk) }
        await session.flush()

        #expect(log.partials.contains("open safari"))
        #expect(log.finals == ["open safari"])
        #expect(fallbackCreated.value == 0)
        #expect(log.failures.isEmpty)
    }

    @MainActor @Test("B: service not running falls back once across utterances")
    func serviceDownUsesFallbackOnce() async throws {
        let missingFolder = URL(fileURLWithPath: "/tmp/sf-missing-\(UUID().uuidString.prefix(8))", isDirectory: true)
        let fallbackCreated = Counter()
        let (session, log) = makeSession(serviceFolder: missingFolder) {
            fallbackCreated.increment()
            return CountingTranscriber(text: "local parakeet")
        }
        defer { session.stop() }

        session.feeder.feed(speechChunk)
        await session.flush()
        session.feeder.feed(speechChunk)
        await session.flush()

        #expect(log.finals == ["local parakeet", "local parakeet"])
        #expect(fallbackCreated.value == 1)
        #expect(log.failures.isEmpty)
    }

    @MainActor @Test("C: service not running and Parakeet missing emits a voice failure")
    func serviceDownAndFallbackMissingReportsFailure() async throws {
        let missingFolder = URL(fileURLWithPath: "/tmp/sf-missing-\(UUID().uuidString.prefix(8))", isDirectory: true)
        let (session, log) = makeSession(serviceFolder: missingFolder) {
            throw VoiceEngineError.parakeetDirectoryMissing
        }
        defer { session.stop() }

        session.feeder.feed(speechChunk)
        await session.flush()

        #expect(log.finals.isEmpty)
        #expect(log.failures.count == 1)
        #expect(log.failures.first?.contains("Parakeet") == true)
    }

    @MainActor @Test("D: service stops midway, fallback answers, then service is used again")
    func serviceStopsAndReturns() async throws {
        let service = try FakeModelService(mode: .reply("from service 1"))
        try service.start()
        defer { service.cleanup() }

        let fallbackCreated = Counter()
        let (session, log) = makeSession(serviceFolder: service.folder) {
            fallbackCreated.increment()
            return CountingTranscriber(text: "from fallback")
        }
        defer { session.stop() }

        session.feeder.feed(speechChunk)
        await session.flush()
        #expect(log.finals == ["from service 1"])
        #expect(fallbackCreated.value == 0)

        service.setMode(.dropAfterRequest)
        session.feeder.feed(speechChunk)
        await session.flush()
        #expect(log.finals == ["from service 1", "from fallback"])
        #expect(fallbackCreated.value == 1)

        service.setMode(.reply("from service 2"))
        session.feeder.feed(speechChunk)
        await session.flush()
        #expect(log.finals == ["from service 1", "from fallback", "from service 2"])

        // Skyfall's own model was let go once the service answered, so it is
        // made anew: two models never stay loaded.
        service.setMode(.dropAfterRequest)
        session.feeder.feed(speechChunk)
        await session.flush()
        #expect(fallbackCreated.value == 2)
    }

    @MainActor @Test("E: service hangs, times out cleanly, and later utterances work")
    func serviceTimeoutThenRecovers() async throws {
        let service = try FakeModelService(mode: .hang)
        try service.start()
        defer { service.cleanup() }

        let fallbackCreated = Counter()
        let (session, log) = makeSession(serviceFolder: service.folder, serviceTimeout: 0.3) {
            fallbackCreated.increment()
            return CountingTranscriber(text: "after timeout")
        }
        defer { session.stop() }

        let started = ContinuousClock.now
        session.feeder.feed(speechChunk)
        await session.flush()
        let elapsed = ContinuousClock.now - started

        #expect(elapsed < .seconds(3))
        #expect(log.finals == ["after timeout"])
        #expect(fallbackCreated.value == 1)

        service.setMode(.reply("recovered"))
        session.feeder.feed(speechChunk)
        await session.flush()
        #expect(log.finals == ["after timeout", "recovered"])
    }

    @MainActor @Test("F: reset during an in-flight request emits no late text and does not hang")
    func resetCancelsInFlightRequest() async throws {
        let service = try FakeModelService(mode: .reply("late text", delayMs: 400))
        try service.start()
        defer { service.cleanup() }

        let fallbackCreated = Counter()
        let (session, log) = makeSession(serviceFolder: service.folder, serviceTimeout: 5) {
            fallbackCreated.increment()
            return CountingTranscriber(text: "wrong fallback")
        }
        defer { session.stop() }

        // Start a final without waiting for decodeTail to finish.
        for _ in 0..<6 { session.feeder.feed(speechChunk) }
        for _ in 0..<3 { session.feeder.feed(silenceChunk) }
        await session.feeder.drain()

        let resetStarted = ContinuousClock.now
        await session.reset()
        #expect(ContinuousClock.now - resetStarted < .milliseconds(500))

        // Wait longer than the fake service's 400 ms delay.
        try await Task.sleep(for: .milliseconds(600))
        #expect(log.partials.isEmpty)
        #expect(log.finals.isEmpty)
        #expect(log.failures.isEmpty)
        #expect(fallbackCreated.value == 0)
    }

    @MainActor @Test("F: stop during an in-flight request emits no late text and does not hang")
    func stopCancelsInFlightRequest() async throws {
        let service = try FakeModelService(mode: .reply("late after stop", delayMs: 400))
        try service.start()
        defer { service.cleanup() }

        let fallbackCreated = Counter()
        let (session, log) = makeSession(serviceFolder: service.folder, serviceTimeout: 5) {
            fallbackCreated.increment()
            return CountingTranscriber(text: "wrong fallback")
        }

        for _ in 0..<6 { session.feeder.feed(speechChunk) }
        for _ in 0..<3 { session.feeder.feed(silenceChunk) }
        await session.feeder.drain()

        let stopStarted = ContinuousClock.now
        session.stop()
        #expect(ContinuousClock.now - stopStarted < .milliseconds(500))

        try await Task.sleep(for: .milliseconds(600))
        #expect(log.partials.isEmpty)
        #expect(log.finals.isEmpty)
        #expect(log.failures.isEmpty)
        #expect(fallbackCreated.value == 0)
    }

    @MainActor @Test("G: another engine still delivers a sentence that a reset interrupts")
    func otherEnginesKeepLateText() async throws {
        let engine = VoiceEngine(
            segmenter: SpeechSegmenter(detector: TestDetector()),
            serviceFolder: URL(fileURLWithPath: "/tmp/sf-missing"),
            fallback: { SlowTranscriber() }
        )
        let session = UnifiedVoiceSession(kind: .parakeet)
        let log = EventLog()
        session.setHandler { log.events.append($0) }
        session.start(engine: engine, silenceMs: 200)
        defer { session.stop() }

        session.feeder.feed(speechChunk)
        for _ in 0..<3 { session.feeder.feed(silenceChunk) }
        await session.feeder.drain()
        try await Task.sleep(for: .milliseconds(150))
        await session.reset()
        try await Task.sleep(for: .milliseconds(600))
        #expect(log.finals == ["slow"])
    }

    @Test("G: default voice engine stays parakeet")
    func defaultEngineUnchanged() throws {
        let suite = NSTemporaryDirectory() + "skyfall.voice.default.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        #expect(VoiceSettings(defaults: defaults).engine == .parakeet)
    }
}
