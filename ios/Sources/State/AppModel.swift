import Foundation
import SwiftUI

@MainActor
final class AppModel: ObservableObject {
    private enum Keys {
        static let base = "wan.serverBase"
        static let token = "wan.token"
    }

    @Published var serverBase: String {
        didSet { defaults.set(serverBase, forKey: Keys.base) }
    }
    @Published var token: String {
        didSet { defaults.set(token, forKey: Keys.token) }
    }
    @Published var params = GenParams()

    private let defaults: UserDefaults

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        serverBase = defaults.string(forKey: Keys.base) ?? ""
        token = defaults.string(forKey: Keys.token) ?? ""
    }

    var baseURL: URL? {
        let raw = serverBase.trimmingCharacters(in: .whitespacesAndNewlines)
        guard raw.hasPrefix("http://") || raw.hasPrefix("https://") else { return nil }
        // Dev servers bind IPv4, but darwin resolves `localhost` to ::1 first and
        // the request dies with "Connection refused". Pinning the address avoids it.
        let hostless = raw.replacingOccurrences(of: "://localhost", with: "://127.0.0.1")
        return hostless.hasSuffix("/") ? URL(string: hostless) : URL(string: hostless + "/")
    }

    var isConfigured: Bool { baseURL != nil }

    func makeBackend() -> HTTPBackend {
        HTTPBackend(base: baseURL, token: token)
    }
}
