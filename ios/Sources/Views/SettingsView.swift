import SwiftUI

struct SettingsView: View {
    @EnvironmentObject private var model: AppModel

    @State private var probing = false
    @State private var probeResult: String?

    var body: some View {
        NavigationStack {
            Form {
                Section("Backend") {
                    TextField("Server URL", text: $model.serverBase, prompt: Text("http://192.168.1.20:8000/"))
                        .keyboardType(.URL)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                    SecureField("Token (optional)", text: $model.token)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                    Button(probing ? "Checking…" : "Check connection", action: check)
                        .disabled(!model.isConfigured || probing)
                    if let probeResult {
                        Text(probeResult).font(.footnote).foregroundStyle(.secondary)
                    }
                }

                Section("Notes") {
                    Text("The URL is read at request time, so pointing the app at a different host needs no rebuild. A plain http:// address only works on a device you have allowed it for, or in the simulator.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .navigationTitle("Server")
        }
    }

    private func check() {
        probing = true
        probeResult = nil
        let base = model.baseURL
        let token = model.token
        Task {
            do {
                let health = try await HTTPBackend(base: base, token: token).fetchHealth()
                await MainActor.run {
                    probeResult = "Reachable. Backend reports: \(health)"
                    probing = false
                }
            } catch {
                await MainActor.run {
                    probeResult = error.localizedDescription
                    probing = false
                }
            }
        }
    }
}
