import SwiftUI
import PhotosUI

struct ComposeView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var runner: JobRunner

    @State private var pickerItem: PhotosPickerItem?
    @State private var imageData: Data?
    @State private var imagePreview: Image?
    @State private var showResult = false

    private var canGenerate: Bool {
        imageData != nil && model.isConfigured && runner.phase != .submitting && runner.phase != .running
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("Source image") {
                    PhotosPicker(selection: $pickerItem, matching: .images) {
                        Label(imageData == nil ? "Choose a photo" : "Replace photo",
                             systemImage: "photo.on.rectangle.angled")
                    }
                    if let imagePreview {
                        imagePreview.resizable().scaledToFit().frame(maxHeight: 220)
                    }
                }

                Section("Prompt") {
                    TextField("Motion you want", text: $model.params.prompt, axis: .vertical)
                        .lineLimit(2...4)
                    TextField("Negative prompt", text: $model.params.negativePrompt, axis: .vertical)
                        .lineLimit(1...3)
                        .font(.callout)
                }

                Section("LoRA") {
                    TextField("HF repo id", text: $model.params.loraRepo)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                    TextField("File name", text: $model.params.loraFile)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                    VStack(alignment: .leading) {
                        Text("Strength \(model.params.loraStrength, specifier: "%.2f")")
                        Slider(value: $model.params.loraStrength, in: 0...2)
                    }
                }

                Section("Output") {
                    Stepper("Steps: \(model.params.steps)", value: $model.params.steps, in: 4...60)
                    VStack(alignment: .leading) {
                        Text("Guidance \(model.params.guidanceScale, specifier: "%.1f")")
                        Slider(value: $model.params.guidanceScale, in: 0.5...10)
                    }
                    Picker("Length", selection: $model.params.frames) {
                        Text("3.4s · 81f").tag(81)
                        Text("5.0s · 121f").tag(121)
                    }
                    HStack {
                        Text("Resolution")
                        Spacer()
                        Text("\(model.params.height)×\(model.params.width)")
                            .foregroundStyle(.secondary)
                    }
                    TextField("Seed", value: $model.params.seed, format: .number)
                        .keyboardType(.numberPad)
                }

                if !model.isConfigured {
                    Section {
                        Label("Set a server URL in the Server tab first.", systemImage: "exclamationmark.triangle")
                            .font(.callout)
                            .foregroundStyle(.orange)
                    }
                }

                Section {
                    Button("Generate", action: generate)
                        .disabled(!canGenerate)
                        .frame(maxWidth: .infinity)
                }

                if let status = runner.status, runner.phase == .running {
                    Section("Status") {
                        ProgressRow(status: status)
                    }
                }
            }
            .navigationTitle("Wan 2.2")
            .onChange(of: pickerItem) { _, newItem in
                Task { await load(newItem) }
            }
            .onChange(of: runner.phase) { _, newPhase in
                if case .succeeded = newPhase {
                    showResult = true
                }
            }
            .navigationDestination(isPresented: $showResult) {
                if case .succeeded(let url) = runner.phase {
                    ResultView(videoURL: url)
                }
            }
        }
    }

    private func load(_ item: PhotosPickerItem?) async {
        guard let item, let data = try? await item.loadTransferable(type: Data.self) else { return }
        guard let uiImage = UIImage(data: data) else { return }
        let resized = uiImage.wanDownscaled(maxDimension: 1280)
        guard let jpeg = resized.jpegData(compressionQuality: 0.85) else { return }
        await MainActor.run {
            imageData = jpeg
            imagePreview = Image(uiImage: resized)
        }
    }

    private func generate() {
        guard let imageData else { return }
        model.params.height = Geometry.snap(model.params.height)
        model.params.width = Geometry.snap(model.params.width)
        model.params.frames = Geometry.snapFrames(model.params.frames)
        showResult = false
        runner.start(backend: model.makeBackend(), image: imageData, params: model.params)
    }
}

private struct ProgressRow: View {
    let status: JobStatus

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(status.stage.rawValue.capitalized)
            if let progress = status.progress {
                ProgressView(value: min(max(progress, 0), 1))
            } else {
                ProgressView()
            }
            if let position = status.position {
                Text("Queue position \(position)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            if let eta = status.etaSeconds {
                Text("ETA \(Int(eta))s")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }
}
