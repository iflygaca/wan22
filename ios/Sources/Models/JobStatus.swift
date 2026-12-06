import Foundation

struct JobStatus: Codable, Equatable {
    enum Stage: String, Codable {
        case queued
        case generating
        case succeeded
        case failed
    }

    let jobId: String
    let stage: Stage
    let position: Int?
    let etaSeconds: Double?
    let progress: Double?
    let videoUrl: String?
    let error: String?

    enum CodingKeys: String, CodingKey {
        case jobId = "job_id"
        case stage
        case position
        case etaSeconds = "eta_seconds"
        case progress
        case videoUrl = "video_url"
        case error
    }

    var isTerminal: Bool {
        stage == .succeeded || stage == .failed
    }
}
