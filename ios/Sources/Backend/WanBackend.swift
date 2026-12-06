import Foundation

protocol WanBackend: Sendable {
    func submit(image: Data, params: GenParams) async throws -> String
    func status(jobId: String) async throws -> JobStatus
    func download(jobId: String) async throws -> URL
}

extension WanBackend {
    func poll(jobId: String, interval: TimeInterval = 2.0) -> AsyncThrowingStream<JobStatus, any Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    while !Task.isCancelled {
                        let next = try await status(jobId: jobId)
                        continuation.yield(next)
                        if next.isTerminal {
                            continuation.finish()
                            return
                        }
                        try await Task.sleep(nanoseconds: UInt64(interval * 1_000_000_000))
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
