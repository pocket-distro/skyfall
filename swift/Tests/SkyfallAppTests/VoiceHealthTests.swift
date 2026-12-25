import Foundation
import SkyfallSession
import Testing
@testable import SkyfallApp

@MainActor @Suite struct VoiceHealthTests {
    @Test("The message about missing models goes once they are installed; other errors stay")
    func clearMissing() {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("none-\(UUID().uuidString)")
        var snapshot = SessionSnapshot()
        snapshot.apply(.error("voice stack unavailable"))
        VoiceHealth().process(.error("voice stack unavailable"), snapshot: &snapshot, modelsRoot: root)
        #expect(snapshot.statusText?.contains("not installed") == true)
        VoiceHealth.clearMissing(&snapshot)
        #expect(snapshot.statusText == nil)
        #expect(!snapshot.statusIsError)

        snapshot.apply(.error("microphone failed to start"))
        VoiceHealth.clearMissing(&snapshot)
        #expect(snapshot.statusIsError)
    }

    @Test("Voice that did not start for want of models says which, and that opens the bar")
    func missingModelsOpenTheBar() {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("none-\(UUID().uuidString)")
        let failed = SessionEvent.voiceFailed("voice stack unavailable")
        var snapshot = SessionSnapshot()
        snapshot.apply(failed)
        VoiceHealth().process(failed, snapshot: &snapshot, modelsRoot: root)
        #expect(snapshot.statusText?.contains("not installed") == true)
        #expect(snapshot.isAttending(wakes: true))
        VoiceHealth.clearMissing(&snapshot)
        #expect(!snapshot.isAttending(wakes: true))
    }

    @Test("A dead microphone is reported after a failed request, once its card has gone")
    func silenceAfterAFailedRequest() {
        let root = FileManager.default.temporaryDirectory
        let health = VoiceHealth()
        var snapshot = SessionSnapshot()
        func hear(at now: Date) {
            snapshot.apply(.inputLevel(0))
            health.process(
                .inputLevel(0), snapshot: &snapshot, modelsRoot: root, engine: .appleSpeechAnalyzer, now: now
            )
        }
        snapshot.apply(.requestStarted(id: "1", text: "Open Mail"))
        snapshot.apply(.error("Failed"))
        snapshot.apply(.responseDone(.failed))
        snapshot.apply(.state(.listening))
        let start = Date()
        hear(at: start)
        hear(at: start.addingTimeInterval(3.5))
        #expect(snapshot.statusText == "Failed")
        hear(at: start.addingTimeInterval(5))
        #expect(snapshot.statusText?.hasPrefix("No sound") == true)
        #expect(snapshot.isAttending(wakes: true))
    }

    @Test("With hold-to-talk a microphone is silent only while the key is down")
    func silenceWithHoldToTalk() {
        let root = FileManager.default.temporaryDirectory
        let health = VoiceHealth()
        var snapshot = SessionSnapshot()
        snapshot.apply(.state(.listening))
        func hear(at now: Date) {
            health.process(
                .inputLevel(0), snapshot: &snapshot, modelsRoot: root, engine: .appleSpeechAnalyzer,
                holdToTalk: true, now: now
            )
        }
        let start = Date()
        hear(at: start)
        hear(at: start.addingTimeInterval(10))
        #expect(!snapshot.statusIsError)
        snapshot.apply(.holdingToTalk(true))
        hear(at: start.addingTimeInterval(11))
        #expect(!snapshot.statusIsError)
        hear(at: start.addingTimeInterval(15))
        #expect(snapshot.statusIsError)
    }

    @Test("Shared engine needs runtime and detector, not Parakeet, and keeps service errors visible")
    func sharedMissingPartsAndFailure() {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("shared-\(UUID().uuidString)")
        let missing = VoiceHealth.missingVoiceParts(modelsRoot: root, engine: .shared)
        #expect(missing.contains("speech runtime"))
        #expect(missing.contains("voice detector"))
        #expect(!missing.contains("Parakeet speech model"))

        let message = "Shared speech service is not running and Parakeet is not installed. Start the service or download Parakeet in Settings › Models."
        var snapshot = SessionSnapshot()
        snapshot.apply(.voiceFailed(message))
        VoiceHealth().process(.voiceFailed(message), snapshot: &snapshot, modelsRoot: root, engine: .shared)
        #expect(snapshot.statusText == message)
        #expect(snapshot.statusIsError)
        #expect(snapshot.errorIsAboutVoice)
        #expect(!snapshot.isVoiceMissingError)
    }
}
