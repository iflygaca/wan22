import XCTest
@testable import WanClient

final class ModelTests: XCTestCase {
    func testFramesSnapToFourKPlusOne() {
        XCTAssertEqual(Geometry.snapFrames(100), 97)
        XCTAssertEqual(Geometry.snapFrames(81), 81)
        XCTAssertEqual(Geometry.snapFrames(1), 5)
        XCTAssertEqual(Geometry.snapFrames(500), 121)
    }

    func testDimensionsSnapToMultipleOf32() {
        XCTAssertEqual(Geometry.snap(500), 480)
        XCTAssertEqual(Geometry.snap(700), 672)
        XCTAssertEqual(Geometry.snap(480), 480)
        XCTAssertEqual(Geometry.snap(1), 32)
    }

    func testParamsEncodeToSnakeCase() throws {
        var params = GenParams()
        params.prompt = "cinematic motion"
        params.loraRepo = "someone/wan-loras"
        params.frames = 81
        let data = try JSONEncoder().encode(params)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(json["negative_prompt"] as? String, "")
        XCTAssertEqual(json["lora_repo"] as? String, "someone/wan-loras")
        XCTAssertEqual(json["guidance_scale"] as? Double, 5.0)
        XCTAssertNil(json["loraRepo"])
    }

    func testJobStatusDecodesTerminalStage() throws {
        let raw = """
        {"job_id":"abc","stage":"succeeded","position":null,"eta_seconds":null,
         "progress":1.0,"video_url":"/jobs/abc/video","error":null}
        """
        let status = try JSONDecoder().decode(JobStatus.self, from: Data(raw.utf8))
        XCTAssertEqual(status.stage, .succeeded)
        XCTAssertTrue(status.isTerminal)
        XCTAssertEqual(status.progress, 1.0)
    }

    func testFailedStageIsTerminalAndQueuedIsNot() throws {
        let raw = "{\"job_id\":\"x\",\"stage\":\"queued\"}"
        let queued = try JSONDecoder().decode(JobStatus.self, from: Data(raw.utf8))
        XCTAssertFalse(queued.isTerminal)
        XCTAssertEqual(queued.position, nil)
    }
}
