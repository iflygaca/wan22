import Foundation

struct GenParams: Codable, Equatable {
    var prompt: String = ""
    var negativePrompt: String = ""
    var loraRepo: String = ""
    var loraFile: String = ""
    var loraStrength: Double = 1.0
    var steps: Int = 30
    var guidanceScale: Double = 5.0
    var frames: Int = 81
    var height: Int = 480
    var width: Int = 832
    var seed: Int = 0

    var trimmedLoraRepo: String? {
        let value = loraRepo.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? nil : value
    }

    var trimmedLoraFile: String? {
        let value = loraFile.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? nil : value
    }

    enum CodingKeys: String, CodingKey {
        case prompt
        case negativePrompt = "negative_prompt"
        case loraRepo = "lora_repo"
        case loraFile = "lora_file"
        case loraStrength = "lora_strength"
        case steps
        case guidanceScale = "guidance_scale"
        case frames
        case height
        case width
        case seed
    }
}
