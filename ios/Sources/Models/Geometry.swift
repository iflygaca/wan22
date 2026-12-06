import Foundation

enum Geometry {
    static let dimensionMultiple = 32
    static let frameMultiple = 4
    static let minFrames = 5
    static let maxFrames = 121
    static let fps = 24

    static func snap(_ value: Int) -> Int {
        let rounded = (value / dimensionMultiple) * dimensionMultiple
        return max(dimensionMultiple, rounded)
    }

    static func snapFrames(_ value: Int) -> Int {
        let clamped = min(max(value, minFrames), maxFrames)
        let k = (clamped - 1) / frameMultiple
        return max(minFrames, k * frameMultiple + 1)
    }
}
