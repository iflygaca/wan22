import AVKit
import Photos
import SwiftUI

struct ResultView: View {
    let videoURL: URL

    @State private var message: String?
    @State private var player: AVPlayer

    init(videoURL: URL) {
        self.videoURL = videoURL
        player = AVPlayer(url: videoURL)
    }

    var body: some View {
        VStack(spacing: 0) {
            VideoPlayer(player: player)
                .aspectRatio(16/9, contentMode: .fit)
            List {
                Section("Clip") {
                    LabeledContent("File", value: videoURL.lastPathComponent)
                    LabeledContent("Size", value: videoURL.fileSizeLabel)
                }
                Section {
                    Button("Save to Photos", action: save)
                    Button("Copy local path") {
                        UIPasteboard.general.string = videoURL.path
                    }
                }
                if let message {
                    Text(message).font(.footnote).foregroundStyle(.secondary)
                }
            }
        }
        .navigationTitle("Result")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear {
            player.play()
        }
        .onDisappear {
            player.pause()
        }
    }

    private func save() {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { state in
            guard state == .authorized || state == .limited else {
                fail("Photos permission was not granted.")
                return
            }
            PHPhotoLibrary.shared().performChanges({
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: self.videoURL)
            }) { success, error in
                if success {
                    fail("Saved.")
                } else {
                    fail(error?.localizedDescription ?? "Save failed.")
                }
            }
        }
    }

    private func fail(_ text: String) {
        Task { @MainActor in message = text }
    }
}

extension URL {
    var fileSizeLabel: String {
        let bytes = (try? resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        let formatter = ByteCountFormatter()
        formatter.allowedUnits = [.useMB]
        return formatter.string(fromByteCount: Int64(bytes))
    }
}
