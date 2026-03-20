import AVFoundation

/// Rate-limited, deduplicating text-to-speech.
/// Announces scene changes without spamming the same label repeatedly.
final class SpeechManager: NSObject, ObservableObject {

    @Published var isSpeaking = false

    private let synthesizer = AVSpeechSynthesizer()

    private var lastSpokenText: String = ""
    private var lastSpeakTime:  Date   = .distantPast

    // Re-announce the same scene only after 4 seconds have elapsed
    private let repeatInterval: TimeInterval = 4.0
    
    private var lastSpokenLabel: String = ""

    override init() {
        super.init()
        synthesizer.delegate = self
        configureAudioSession()
    }

    // MARK: - Audio Session

    private func configureAudioSession() {
        do {
            // .spokenAudio mode + .duckOthers: speech lowers background music,
            // then restores it — standard iOS accessibility behaviour.
            try AVAudioSession.sharedInstance().setCategory(
                .playback,
                mode: .spokenAudio,
                options: [.mixWithOthers, .duckOthers]
            )
            try AVAudioSession.sharedInstance().setActive(true)
        } catch {
            print("AVAudioSession error: \(error)")
        }
    }

    // MARK: - Public API

    func speak(label: String, text: String) {
        let now     = Date()
        let isSame  = label == lastSpokenLabel
        let tooSoon = now.timeIntervalSince(lastSpeakTime) < repeatInterval
        guard !(isSame && tooSoon) else { return }

        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }

        lastSpokenLabel = label
        lastSpeakTime   = now

        let utterance             = AVSpeechUtterance(string: text)
        utterance.rate            = AVSpeechUtteranceDefaultSpeechRate * 0.9
        utterance.pitchMultiplier = 1.0
        utterance.voice           = AVSpeechSynthesisVoice(language: "en-US")

        synthesizer.speak(utterance)
        isSpeaking = true
    }

    func stop() {
        synthesizer.stopSpeaking(at: .word)
        isSpeaking = false
    }
}

// MARK: - AVSpeechSynthesizerDelegate

extension SpeechManager: AVSpeechSynthesizerDelegate {

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer,
                           didFinish utterance: AVSpeechUtterance) {
        DispatchQueue.main.async { self.isSpeaking = false }
    }
}
