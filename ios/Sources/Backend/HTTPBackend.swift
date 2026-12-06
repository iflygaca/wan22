import Foundation

struct HTTPBackend: WanBackend {
    let base: URL?
    let token: String
    let session: URLSession

    init(base: URL?, token: String = "", session: URLSession = .shared) {
        self.base = base
        self.token = token
        self.session = session
    }

    private static let boundary = "wan-client-boundary-9f3a"

    private static let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.outputFormatting = [.sortedKeys]
        return e
    }()

    private func url(_ path: String) throws -> URL {
        guard let base, let result = URL(string: path, relativeTo: base) else {
            throw BackendError.notConfigured
        }
        return result
    }

    private func request(_ path: String, method: String = "GET") throws -> URLRequest {
        var req = URLRequest(url: try url(path))
        req.httpMethod = method
        req.timeoutInterval = 60
        if !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        return req
    }

    func submit(image: Data, params: GenParams) async throws -> String {
        let paramsJSON = try Self.encoder.encode(params)
        var req = try request("jobs", method: "POST")
        req.setValue("multipart/form-data; boundary=\(Self.boundary)",
                     forHTTPHeaderField: "Content-Type")
        req.httpBody = Self.multipartBody(image: image, paramsJSON: paramsJSON)

        let (data, response) = try await perform(req)
        try Self.throwIfHTTP(data: data, response: response, expected: 202)
        do {
            let accepted = try JSONDecoder().decode(AcceptedJob.self, from: data)
            return accepted.jobId
        } catch {
            throw BackendError.decoding(String(describing: error))
        }
    }

    func fetchHealth() async throws -> String {
        let req = try request("health")
        let (data, response) = try await perform(req)
        try Self.throwIfHTTP(data: data, response: response, expected: 200)
        if let health = try? JSONDecoder().decode(Health.self, from: data), let name = health.backend {
            return name
        }
        return String(data: data.prefix(120), encoding: .utf8) ?? "ok"
    }

    func status(jobId: String) async throws -> JobStatus {
        let req = try request("jobs/\(jobId)")
        let (data, response) = try await perform(req)
        try Self.throwIfHTTP(data: data, response: response, expected: 200)
        do {
            return try JSONDecoder().decode(JobStatus.self, from: data)
        } catch {
            throw BackendError.decoding(String(describing: error))
        }
    }

    func download(jobId: String) async throws -> URL {
        let req = try request("jobs/\(jobId)/video")
        let (data, response) = try await perform(req)
        try Self.throwIfHTTP(data: data, response: response, expected: 200)
        let dest = FileManager.default.temporaryDirectory
            .appendingPathComponent("wan-\(jobId).mp4")
        try data.write(to: dest, options: .atomic)
        return dest
    }

    private func perform(_ req: URLRequest) async throws -> (Data, URLResponse) {
        do {
            return try await session.data(for: req)
        } catch {
            throw BackendError.transport(error.localizedDescription)
        }
    }

    private static func throwIfHTTP(data: Data, response: URLResponse, expected: Int) throws {
        guard let http = response as? HTTPURLResponse else { return }
        guard http.statusCode == expected else {
            let detail = String(data: data.prefix(400), encoding: .utf8) ?? "<\(data.count) bytes>"
            throw BackendError.http(http.statusCode, detail)
        }
    }

    private static func multipartBody(image: Data, paramsJSON: Data) -> Data {
        var body = Data()
        func append(_ string: String) {
            body.append(Data(string.utf8))
        }
        // No filename here on purpose: a part with a filename is parsed as an
        // upload, and the backend declares params as a string field.
        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"params\"\r\n\r\n")
        body.append(paramsJSON)
        append("\r\n")
        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"image\"; filename=\"input.jpg\"\r\n")
        append("Content-Type: image/jpeg\r\n\r\n")
        body.append(image)
        append("\r\n")
        append("--\(boundary)--\r\n")
        return body
    }

    private struct AcceptedJob: Decodable {
        let jobId: String

        enum CodingKeys: String, CodingKey {
            case jobId = "job_id"
        }
    }

    private struct Health: Decodable {
        let ok: Bool?
        let backend: String?
    }
}

enum BackendError: LocalizedError {
    case notConfigured
    case transport(String)
    case http(Int, String)
    case decoding(String)

    var errorDescription: String? {
        switch self {
        case .notConfigured:
            return "No server URL set. Open Settings and point the app at a running backend."
        case .transport(let message):
            return "Could not reach the server: \(message)"
        case .http(let code, let detail):
            return "Server returned \(code): \(detail)"
        case .decoding(let message):
            return "Unreadable server response: \(message)"
        }
    }
}
