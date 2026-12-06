import Foundation
import SwiftUI

@MainActor
final class JobRunner: ObservableObject {
    enum Phase: Equatable {
        case idle
        case submitting
        case running
        case succeeded(URL)
        case failed(String)
    }

    @Published var phase: Phase = .idle
    @Published var status: JobStatus?
    @Published var jobId: String?

    private var task: Task<Void, Never>?

    func start(backend: WanBackend, image: Data, params: GenParams) {
        cancel()
        phase = .submitting
        status = nil

        task = Task { [weak self] in
            do {
                let id = try await backend.submit(image: image, params: params)
                await MainActor.run {
                    self?.jobId = id
                    self?.phase = .running
                }
                for try await next in backend.poll(jobId: id) {
                    await MainActor.run { self?.status = next }
                    if next.stage == .succeeded {
                        let file = try await backend.download(jobId: id)
                        await MainActor.run { self?.phase = .succeeded(file) }
                        return
                    }
                    if next.stage == .failed {
                        await MainActor.run {
                            self?.phase = .failed(next.error ?? "Generation failed on the server.")
                        }
                        return
                    }
                }
                await MainActor.run {
                    if case .running = self?.phase {
                        self?.phase = .failed("Server stopped reporting this job.")
                    }
                }
            } catch is CancellationError {
                // cancel() already moved the phase.
            } catch {
                await MainActor.run {
                    self?.phase = .failed(error.localizedDescription)
                }
            }
        }
    }

    func cancel() {
        task?.cancel()
        task = nil
        if case .succeeded = phase { return }
        phase = .idle
    }
}
