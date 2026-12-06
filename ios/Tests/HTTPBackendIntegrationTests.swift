import Darwin
import XCTest
@testable import WanClient

/// Runs the app's own transport stack against `stub_server.py` over real HTTP.
/// The port probe is deliberate: a stub that isn't running skips, while a stub
/// that is running but blocked by App Transport Security fails loudly.
final class HTTPBackendIntegrationTests: XCTestCase {
    @MainActor
    func testComposeJobResultLoopOverRealHTTP() async throws {
        guard Self.portOpen(port: 8177) else {
            throw XCTSkip("nothing listening on 127.0.0.1:8177 — start the stub with the command in README.md")
        }
        // Through AppModel on purpose: the base URL is what a human types, and
        // `localhost` is the form the README suggests.
        let model = AppModel(defaults: UserDefaults(suiteName: "WanIntegrationTests")!)
        model.serverBase = "http://localhost:8177/"
        let backend = model.makeBackend()

        let health = try await backend.fetchHealth()
        XCTAssertEqual(health, "stub", "expected the polling stub, got \(health)")

        var params = GenParams()
        params.prompt = "slow push in"
        params.frames = 81
        params.seed = 7

        // A 202 here is also the proof that `params` bound as a form field: sent
        // as a file part instead, FastAPI answers 422.
        let jobID = try await backend.submit(image: StubJPEG.data, params: params)
        XCTAssertFalse(jobID.isEmpty)

        var stages: [JobStatus.Stage] = []
        var terminal: JobStatus?
        for try await status in backend.poll(jobId: jobID, interval: 1.0) {
            stages.append(status.stage)
            if status.isTerminal {
                terminal = status
                break
            }
        }
        XCTAssertEqual(terminal?.stage, .succeeded, "stages observed: \(stages)")
        XCTAssertEqual(terminal?.videoUrl, "/jobs/\(jobID)/video")

        let file = try await backend.download(jobId: jobID)
        let mp4 = try Data(contentsOf: file)
        XCTAssertGreaterThan(mp4.count, 1_000)
        XCTAssertEqual(Array(mp4[4..<8]), Array("ftyp".utf8), "downloaded bytes are not an mp4")
        try? FileManager.default.removeItem(at: file)
    }

    private static func portOpen(port: Int) -> Bool {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(UInt16(port)).bigEndian
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        return withUnsafePointer(to: &addr) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0
            }
        }
    }
}

private enum StubJPEG {
    static let data = Data(base64Encoded: """
        /9j/4AAQSkZJRgABAQAASABIAAD/4QBMRXhpZgAATU0AKgAAAAgAAYdpAAQAAAABAAAAGgAAAAAAA6ABAAMAAAABAAEAAKACAAQAAAABAAAAHaADAAQAAAABAAAAQAAAAAD/wAARCABAAB0DASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9sAQwACAgICAgIDAgIDBQMDAwUGBQUFBQYIBgYGBgYICggICAgICAoKCgoKCgoKDAwMDAwMDg4ODg4PDw8PDw8PDw8P/9sAQwECAgIEBAQHBAQHEAsJCxAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQ/90ABAAC/9oADAMBAAIRAxEAPwD9vp7GfbbRadc/YIbcqDHHEhVo1wAgBHygAYG3GK0q811Dw14rOu3V9beLdRisrnlbNLOCWGLK4wkmzzBzlvvZ564rrvDtnf2lg0V/ez6hKZCfMni8pgMAbQvpxnPua6wNO7hnngaK3na2c4xIqqxHPYMCPbkVn+H7DVdM0qGy1vVX1u8j3b7uSGK3aTLEjMcIVBgYHA5xk81t7W9DTSCOtMD/0P3Gkniiu1ZzclmjEeIzIIsbs5+UYDe+elaMcvlOsi+YxXs0rkfiCcGtOAwiGPfIUYjoGx39KuRGM5Mbl/xzXTKu9jNUo3vYzf7Tl/55j86pXE7XDhmAXAxxXS/hWLqf+tQ+1RCSvsaH/9H91VGpB08uREgI5Bch/wAB0xV4Q6iRkOSD/tVWfWdNsFit7u9ht5GUEJIcE5JAI5FbNrd217F59pIJY8kblPGR1FaOeoGf5Gpf3z/31VO4SdHAnOWI9c10n4Vjan/rE+lVCd2B/9L9xrq6tjLFBJez20mMBInChuTzgqefxq3ag20nmG6uZ+MbZZAy/XAUVBdy+TJEBdXcIeP7kFr5yEkn5i4ifB9s+nFVNLi8UXGrSXdxMp0tlCpE0AjkDqTuYk4ODxgbRj1rtVZuLi3ovxOeVOKkpWuzo/t4/wBv/vof4VVuJ/PZTgjaMcnJqPT9O1prcrql2pm3uQ0caqNhPyDGOoHep7mA26xRM5kZVwXIALH1OMD9Kwg1fQ6D/9k=
        """)!
}
