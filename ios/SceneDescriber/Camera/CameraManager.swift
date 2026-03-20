import AVFoundation
import Combine

/// Owns the AVCaptureSession, requests permission, and forwards
/// raw CVPixelBuffer frames to the classifier via a closure.
final class CameraManager: NSObject, ObservableObject {

    @Published var permissionGranted = false
    @Published var previewLayer: AVCaptureVideoPreviewLayer?

    private let session      = AVCaptureSession()
    private let frameOutput  = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "com.scenedescriber.session")
    private let frameQueue   = DispatchQueue(label: "com.scenedescriber.frames",
                                             qos: .userInitiated)

    /// Called on frameQueue for every captured camera frame.
    var onFrame: ((CVPixelBuffer) -> Void)?

    override init() {
        super.init()
        requestPermission()
    }

    // MARK: - Permission

    private func requestPermission() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            permissionGranted = true
            setupSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async { self?.permissionGranted = granted }
                if granted { self?.setupSession() }
            }
        default:
            permissionGranted = false
        }
    }

    // MARK: - Session Setup

    private func setupSession() {
        sessionQueue.async { [weak self] in
            guard let self else { return }

            self.session.beginConfiguration()
            self.session.sessionPreset = .hd1280x720   // Quality / throughput balance

            // Back wide-angle camera as input
            guard
                let device = AVCaptureDevice.default(.builtInWideAngleCamera,
                                                     for: .video, position: .back),
                let input  = try? AVCaptureDeviceInput(device: device),
                self.session.canAddInput(input)
            else { return }
            self.session.addInput(input)

            // BGRA pixel buffers — Vision's native format; no conversion overhead
            self.frameOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
            // Always drop late frames — we want the *freshest* frame, not a queue
            self.frameOutput.alwaysDiscardsLateVideoFrames = true
            self.frameOutput.setSampleBufferDelegate(self, queue: self.frameQueue)

            guard self.session.canAddOutput(self.frameOutput) else { return }
            self.session.addOutput(self.frameOutput)

            // Lock orientation to portrait so Vision receives correctly-oriented frames
            self.frameOutput.connection(with: .video)?.videoOrientation = .portrait

            self.session.commitConfiguration()
            self.session.startRunning()

            DispatchQueue.main.async {
                let layer = AVCaptureVideoPreviewLayer(session: self.session)
                layer.videoGravity = .resizeAspectFill
                self.previewLayer = layer
            }
        }
    }

    func stop() {
        sessionQueue.async { [weak self] in
            self?.session.stopRunning()
        }
    }
}

// MARK: - AVCaptureVideoDataOutputSampleBufferDelegate

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {

    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        onFrame?(pixelBuffer)
    }
}
