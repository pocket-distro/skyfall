import Foundation
import SharedSpeech
import SkyfallCore
import SkyfallVoice

// ---------------------------------------------------------------------------
// VoiceEngine — round 6's recommended stack: sherpa-onnx Parakeet TDT v3 with
// Silero VAD at a 300 ms silence threshold, dlopen'd like the bench does.
// ---------------------------------------------------------------------------

public enum VoiceEngineError: Error {
    case sherpaLibraryMissing
    case parakeetDirectoryMissing
    case qwen3ASRDirectoryMissing
    case vadModelMissing
}

/// The Parakeet TDT v3 (int8) directory under `<models root>/voice/`.
public func parakeetDirectory(modelsRoot: URL) -> URL? {
    let root = modelsRoot.appendingPathComponent("voice")
    let preferred = root.appendingPathComponent("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")
    if FileManager.default.fileExists(atPath: preferred.appendingPathComponent("encoder.int8.onnx").path) {
        return preferred
    }
    guard let entries = try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else {
        return nil
    }
    for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) where entry.hasDirectoryPath {
        if !entry.lastPathComponent.contains("qwen3"),
           FileManager.default.fileExists(atPath: entry.appendingPathComponent("encoder.int8.onnx").path),
           FileManager.default.fileExists(atPath: entry.appendingPathComponent("joiner.int8.onnx").path)
        {
            return entry
        }
    }
    return nil
}

/// The Qwen3-ASR 0.6B (int8) directory under `<models root>/voice/`.
public func qwen3ASRDirectory(modelsRoot: URL) -> URL? {
    let root = modelsRoot.appendingPathComponent("voice")
    let preferred = root.appendingPathComponent("sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25")
    if FileManager.default.fileExists(atPath: preferred.appendingPathComponent("conv_frontend.onnx").path),
       FileManager.default.fileExists(atPath: preferred.appendingPathComponent("encoder.int8.onnx").path)
    {
        return preferred
    }
    guard let entries = try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else {
        return nil
    }
    for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) where entry.hasDirectoryPath {
        if entry.lastPathComponent.contains("qwen3-asr"),
           FileManager.default.fileExists(atPath: entry.appendingPathComponent("conv_frontend.onnx").path),
           FileManager.default.fileExists(atPath: entry.appendingPathComponent("encoder.int8.onnx").path)
        {
            return entry
        }
    }
    return nil
}

private final class UncheckedBox<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}

private final class SherpaTranscriber: SpeechTranscriber, @unchecked Sendable {
    private let lock = NSLock()
    private let recognizer: SherpaRecognizer

    init(recognizer: SherpaRecognizer) {
        self.recognizer = recognizer
    }

    func transcribe(_ samples: [Float], language: String?) async throws -> Transcript {
        let box = UncheckedBox(recognizer)
        let lock = self.lock
        let text = try await Task.detached(priority: .userInitiated) {
            try lock.withLock {
                try box.value.transcribe(samples)
            }
        }.value
        return Transcript(text: text, model: "parakeet")
    }
}

/// The sherpa handles are used from the audio thread (VAD accept/pop), the
/// segment queue (transcribe), and the session thread (reset) — one owner per
/// handle at a time, by construction; the class itself carries no state.
public final class VoiceEngine: @unchecked Sendable {
    public static var defaultServiceFolder: URL {
        .applicationSupportDirectory.appending(path: "LocalModelService")
    }

    private enum Backend: @unchecked Sendable {
        case sherpa(SherpaRecognizer)
        case shared(FallbackTranscriber)
    }

    public let library: SherpaLibrary?
    public let recognizer: SherpaRecognizer?
    public let segmenter: SpeechSegmenter
    private let backend: Backend

    /// - Parameter silenceMs: the VAD silence threshold that closes a
    ///   segment; 300 is round 6's recommendation, the early-endpoint
    ///   measurement runs 200.
    public init(modelsRoot: URL, silenceMs: Double = 300, model: SherpaModel = .parakeet) throws {
        let (loadedLibrary, vad) = try Self.loadVad(modelsRoot: modelsRoot, silenceMs: silenceMs)

        let modelDir: URL
        switch model {
        case .qwen3ASR:
            guard let dir = qwen3ASRDirectory(modelsRoot: modelsRoot) else {
                throw VoiceEngineError.qwen3ASRDirectoryMissing
            }
            modelDir = dir
        default:
            guard let parakeet = parakeetDirectory(modelsRoot: modelsRoot) else {
                throw VoiceEngineError.parakeetDirectoryMissing
            }
            modelDir = parakeet
        }
        let loadedRecognizer = try SherpaRecognizer(
            library: loadedLibrary, model: model, paths: SherpaModelPaths(directory: modelDir)
        )
        library = loadedLibrary
        recognizer = loadedRecognizer
        segmenter = SpeechSegmenter(detector: vad)
        backend = .sherpa(loadedRecognizer)
    }

    /// Loads only the sherpa library and Silero VAD; recognition tries the
    /// shared model service first and falls back to local Parakeet lazily.
    public static func shared(
        modelsRoot: URL,
        silenceMs: Double = 300,
        serviceFolder: URL = defaultServiceFolder,
        serviceTimeout: TimeInterval = 60
    ) throws -> VoiceEngine {
        let (loadedLibrary, vad) = try loadVad(modelsRoot: modelsRoot, silenceMs: silenceMs)
        let libBox = UncheckedBox(loadedLibrary)
        let transcriber = FallbackTranscriber(
            primary: ServiceTranscriber(folder: serviceFolder, timeout: serviceTimeout),
            fallback: {
                guard let parakeet = parakeetDirectory(modelsRoot: modelsRoot) else {
                    throw VoiceEngineError.parakeetDirectoryMissing
                }
                let recognizer = try SherpaRecognizer(
                    library: libBox.value,
                    model: .parakeet,
                    paths: SherpaModelPaths(directory: parakeet)
                )
                return SherpaTranscriber(recognizer: recognizer)
            }
        )
        return VoiceEngine(
            library: loadedLibrary,
            recognizer: nil,
            segmenter: SpeechSegmenter(detector: vad),
            backend: .shared(transcriber)
        )
    }

    init(
        segmenter: SpeechSegmenter,
        serviceFolder: URL,
        serviceTimeout: TimeInterval = 60,
        fallback: @escaping @Sendable () throws -> any SpeechTranscriber
    ) {
        library = nil
        recognizer = nil
        self.segmenter = segmenter
        backend = .shared(
            FallbackTranscriber(
                primary: ServiceTranscriber(folder: serviceFolder, timeout: serviceTimeout),
                fallback: fallback
            )
        )
    }

    private init(
        library: SherpaLibrary?,
        recognizer: SherpaRecognizer?,
        segmenter: SpeechSegmenter,
        backend: Backend
    ) {
        self.library = library
        self.recognizer = recognizer
        self.segmenter = segmenter
        self.backend = backend
    }

    /// Transcribe 16 kHz mono samples off the main actor.
    public func transcribe(_ samples: [Float]) async throws -> String {
        switch backend {
        case .sherpa(let recognizer):
            let box = UncheckedBox(recognizer)
            return try await Task.detached(priority: .userInitiated) {
                try box.value.transcribe(samples)
            }.value
        case .shared(let transcriber):
            let text = try await transcriber.transcribe(samples, language: nil).text
            // The service answered: don't keep Skyfall's own model loaded too.
            if await transcriber.lastFallbackReason == nil { await transcriber.unloadFallback() }
            return text
        }
    }

    private static func loadVad(modelsRoot: URL, silenceMs: Double) throws -> (SherpaLibrary, SherpaVad) {
        guard let libraryPath = sherpaLibraryPath(modelsRoot: modelsRoot) else {
            throw VoiceEngineError.sherpaLibraryMissing
        }
        // The dylib loads libonnxruntime.dylib through @rpath; set the search
        // path before dlopen, like the voice bench does.
        setenv("DYLD_LIBRARY_PATH", sherpaLibraryDirectory(libraryPath).path, 1)
        let library = try SherpaLibrary(path: libraryPath.path)

        let vadModel = modelsRoot.appendingPathComponent("voice/silero_vad_v5.onnx")
        guard FileManager.default.fileExists(atPath: vadModel.path) else {
            throw VoiceEngineError.vadModelMissing
        }
        // Round 6's recommendation: 300 ms of silence closes a segment.
        let vad = try SherpaVad(
            library: library, vadModel: vadModel,
            settings: VadSettings(minSilenceDuration: Float(silenceMs / 1000))
        )
        return (library, vad)
    }
}