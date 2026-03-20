import SwiftUI
import AVFoundation

/// UIViewRepresentable bridge that hosts AVCaptureVideoPreviewLayer in SwiftUI.
struct CameraPreviewView: UIViewRepresentable {

    let previewLayer: AVCaptureVideoPreviewLayer

    func makeUIView(context: Context) -> _PreviewView {
        _PreviewView(layer: previewLayer)
    }

    func updateUIView(_ uiView: _PreviewView, context: Context) {}
}

// Internal UIView subclass — not part of the public API surface
final class _PreviewView: UIView {

    private let captureLayer: AVCaptureVideoPreviewLayer

    init(layer: AVCaptureVideoPreviewLayer) {
        captureLayer = layer
        super.init(frame: .zero)
        self.layer.addSublayer(captureLayer)
    }

    required init?(coder: NSCoder) { fatalError("unused") }

    override func layoutSubviews() {
        super.layoutSubviews()
        captureLayer.frame = bounds   // Keep preview layer pinned to view bounds
    }
}
