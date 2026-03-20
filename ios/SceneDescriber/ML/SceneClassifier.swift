import Vision
import CoreML
import Combine

/// Wraps the CoreML model in a Vision pipeline.
/// Publishes the latest Prediction on the main thread.
///
/// NOTE: Xcode auto-generates the `SceneDescriber` Swift class
/// when you drag SceneDescriber.mlpackage into the project.
final class SceneClassifier: ObservableObject {

    // MARK: - Types

    struct Prediction: Equatable {
        let label: String
        let confidence: Float       // 0.0 – 1.0

        /// Text read aloud to the user.
        var spokenText: String {
            let readable = label
                .replacingOccurrences(of: "_", with: " ")
                .capitalized
            // Clamp to 0-100 defensively in case the model returns raw logits
            let percent  = Int((min(max(confidence, 0.0), 1.0) * 100).rounded())
            return "You are likely in a \(readable). \(percent) percent confidence."
        }
    }

    // MARK: - Published State

    @Published var currentPrediction: Prediction?
    @Published var isModelLoaded = false

    // MARK: - Private

    // Classify at most once per second — matches speech synthesizer pacing
    private let inferenceInterval: TimeInterval = 1.0
    private var lastInferenceTime: Date = .distantPast

    // VNCoreMLRequest is thread-safe and reused across frames
    private var classificationRequest: VNCoreMLRequest?

    // Minimum confidence threshold — don't speak if the model is unsure
    private let confidenceThreshold: Float = 0.40

    // MARK: - Init

    init() {
        loadModel()
    }

    // MARK: - Model Loading

    private func loadModel() {
        do {
            let config          = MLModelConfiguration()
            config.computeUnits = .all      // ANE → GPU → CPU priority order

            let coreMLModel     = try SceneDescriber(configuration: config)
            let visionModel     = try VNCoreMLModel(for: coreMLModel.model)

            let request = VNCoreMLRequest(model: visionModel) { [weak self] req, err in
                self?.handleResults(req.results, error: err)
            }
            // Vision crops the centre square before resizing to 224×224
            request.imageCropAndScaleOption = .centerCrop

            classificationRequest = request
            isModelLoaded         = true
            print("SceneDescriber loaded ✓")
        } catch {
            print("Failed to load SceneDescriber: \(error)")
        }
    }

    // MARK: - Frame Processing (called on frameQueue)

    func classify(pixelBuffer: CVPixelBuffer) {
        let now = Date()
        guard now.timeIntervalSince(lastInferenceTime) >= inferenceInterval,
              let request = classificationRequest
        else { return }
        lastInferenceTime = now

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, options: [:])
        do {
            try handler.perform([request])
        } catch {
            print("Vision error: \(error)")
        }
    }

    // MARK: - Result Handling (called on frameQueue by Vision)

    private func handleResults(_ results: [VNObservation]?, error: Error?) {
        if let error {
            print("Classification error: \(error)")
            return
        }

        guard
            let top = (results as? [VNClassificationObservation])?.first,
            top.confidence >= confidenceThreshold
        else { return }

        let prediction = Prediction(label: top.identifier, confidence: top.confidence)
        DispatchQueue.main.async { [weak self] in
            self?.currentPrediction = prediction
        }
    }
}
