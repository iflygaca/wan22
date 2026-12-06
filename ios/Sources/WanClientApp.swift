import SwiftUI

@main
struct WanClientAppMain: App {
    @StateObject private var model = AppModel()
    @StateObject private var runner = JobRunner()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(model)
                .environmentObject(runner)
        }
    }
}

struct RootView: View {
    var body: some View {
        TabView {
            ComposeView()
                .tabItem { Label("Generate", systemImage: "video") }
            SettingsView()
                .tabItem { Label("Server", systemImage: "server.rack") }
        }
    }
}
