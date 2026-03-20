import SwiftUI

struct ContentView: View {

    @StateObject private var camera     = CameraManager()
    @StateObject private var classifier = SceneClassifier()
    @StateObject private var speech     = SpeechManager()

    @State private var isMuted           = false
    @State private var showConfidenceBar = true

    var body: some View {
        ZStack {
            cameraLayer
            overlayLayer
        }
        .ignoresSafeArea()
        .onAppear { wirePipeline() }
        .onDisappear { camera.stop(); speech.stop() }
        // Announce every new scene label (unless muted)
        .onChange(of: classifier.currentPrediction?.label) { _, label in
            guard let prediction = classifier.currentPrediction, !isMuted else { return }
            speech.speak(label: prediction.label, text: prediction.spokenText)
        }
    }

    // MARK: - Camera Layer

    @ViewBuilder
    private var cameraLayer: some View {
        if let layer = camera.previewLayer {
            CameraPreviewView(previewLayer: layer)
        } else {
            Color.black
                .overlay(ProgressView("Starting camera…").tint(.white))
        }
    }

    // MARK: - Overlay

    private var overlayLayer: some View {
        VStack(spacing: 0) {
            header
                .padding(.top, 52)   // Clear the Dynamic Island / notch
            Spacer()
            predictionCard
                .padding(.horizontal)
            controlBar
                .padding(.bottom, 34)   // Clear the home indicator
        }
        .padding(.horizontal)
    }

    // MARK: - Header

    private var header: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text("Scene Describer")
                    .font(.headline).foregroundStyle(.white)
                Text("Point camera at your surroundings")
                    .font(.caption).foregroundStyle(.white.opacity(0.7))
            }
            Spacer()
            Circle()
                .fill(classifier.isModelLoaded ? Color.green : Color.orange)
                .frame(width: 10, height: 10)
                .accessibilityLabel(classifier.isModelLoaded ? "Model ready" : "Loading model")
        }
        .padding(14)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    // MARK: - Prediction Card

    @ViewBuilder
    private var predictionCard: some View {
        if let prediction = classifier.currentPrediction {
            VStack(alignment: .leading, spacing: 12) {

                Text(prediction.label
                    .replacingOccurrences(of: "_", with: " ")
                    .capitalized)
                    .font(.system(size: 28, weight: .bold, design: .rounded))
                    .foregroundStyle(.white)
                    .accessibilityLabel("Scene: \(prediction.label)")

                if showConfidenceBar {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Confidence: \(Int(min(prediction.confidence, 1.0) * 100))%")
                            .font(.caption).foregroundStyle(.white.opacity(0.8))
                        GeometryReader { geo in
                            ZStack(alignment: .leading) {
                                Capsule().fill(.white.opacity(0.2))
                                Capsule()
                                    .fill(confidenceColor(prediction.confidence))
                                    .frame(width: geo.size.width * CGFloat(min(prediction.confidence, 1.0)))
                                    .animation(.easeInOut(duration: 0.3),
                                               value: prediction.confidence)
                            }
                        }
                        .frame(height: 8)
                    }
                }

                if speech.isSpeaking {
                    Label("Speaking…", systemImage: "speaker.wave.2.fill")
                        .font(.caption).foregroundStyle(.white.opacity(0.7))
                }
            }
            .padding(20)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20))
            .transition(.move(edge: .bottom).combined(with: .opacity))
            .animation(.spring(response: 0.4), value: prediction.label)
        } else {
            Text("Scanning scene…")
                .font(.subheadline).foregroundStyle(.white.opacity(0.6))
                .padding(.horizontal, 20).padding(.vertical, 12)
                .background(.ultraThinMaterial, in: Capsule())
        }
    }

    // MARK: - Control Bar

    private var controlBar: some View {
        HStack(spacing: 24) {

            // Mute / unmute
            Button {
                isMuted.toggle()
                if isMuted { speech.stop() }
            } label: {
                controlIcon(isMuted ? "speaker.slash.fill" : "speaker.wave.2.fill",
                            tint: isMuted ? .red : .white)
            }
            .accessibilityLabel(isMuted ? "Unmute speech" : "Mute speech")

            // Replay last prediction aloud
            Button {
                if let prediction = classifier.currentPrediction {
                    speech.speak(label: prediction.label, text: prediction.spokenText)
                }
            } label: {
                controlIcon("arrow.counterclockwise", tint: .white)
            }
            .accessibilityLabel("Replay last description")
            .disabled(classifier.currentPrediction == nil)

            // Toggle confidence bar visibility
            Button { showConfidenceBar.toggle() } label: {
                controlIcon(showConfidenceBar ? "chart.bar.fill" : "chart.bar",
                            tint: .white)
            }
            .accessibilityLabel(showConfidenceBar ? "Hide confidence bar" : "Show confidence bar")
        }
        .padding(.top, 16)
    }

    // MARK: - Helpers

    private func controlIcon(_ name: String, tint: Color) -> some View {
        Image(systemName: name)
            .font(.title2)
            .foregroundStyle(tint)
            .padding(16)
            .background(.ultraThinMaterial, in: Circle())
    }

    private func wirePipeline() {
        // Capture [weak classifier] to avoid a retain cycle:
        // ContentView → CameraManager → closure → SceneClassifier
        camera.onFrame = { [weak classifier] buffer in
            classifier?.classify(pixelBuffer: buffer)
        }
    }

    private func confidenceColor(_ c: Float) -> Color {
        switch c {
        case 0.75...: return .green
        case 0.50...: return .yellow
        default:      return .orange
        }
    }
}

#Preview { ContentView() }
