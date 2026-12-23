# POORIA end-to-end tests: Feature, optical flow, motion, tracking, VisionCam, calibration
use Vision.
use Image.
use Feature.
use VisionCam.
use Geometry.
use Conversion.

let f1 as ImageHandle be Image.load("tests/fixtures/scene.png").
let f2 as ImageHandle be Image.load("tests/fixtures/scene_shifted.png").

let orb as Map[Any, Any] be Feature.detect(f1, "orb", 200).
assert(Conversion.expect_int(orb["count"]) > 10, "expected ORB keypoints").

let m as Map[Any, Any] be Feature.match(f1, f2, "orb", 0.75).
assert(Conversion.expect_int(m["match_count"]) > 10, "expected ORB matches").

let h as Map[Any, Any] be Feature.homography(Conversion.expect_list(m["matches"]), 5.0).
assert(Conversion.expect_bool(h["found"]), "expected homography").

let lk as Map[Any, Any] be Feature.optical_flow_sparse(f1, f2, 80).
assert(Conversion.expect_int(lk["count"]) > 10, "expected LK flow points").

let mot as Map[Any, Any] be Feature.motion_detect(f1, f2, 25.0, 100.0).
assert(Conversion.expect_bool(mot["detected"]), "expected motion detection").

let cap as CaptureHandle be VisionCam.open_video("tests/fixtures/motion_video.avi").
assert(cap.width == 320 and cap.height == 240, "unexpected video size").
let fr as Map[Any, Any] be VisionCam.read(cap).
assert(Conversion.expect_bool(fr["ok"]), "video read failed").
VisionCam.release(cap).

let c0 as ImageHandle be Image.load("tests/fixtures/chess_0.png").
let c1 as ImageHandle be Image.load("tests/fixtures/chess_1.png").
let c2 as ImageHandle be Image.load("tests/fixtures/chess_2.png").
let c3 as ImageHandle be Image.load("tests/fixtures/chess_3.png").
let cal as Map[Any, Any] be VisionCam.calibrate_chessboard([c0.id, c1.id, c2.id, c3.id], 9, 6, 0.025).
assert(Conversion.expect_bool(cal["calibrated"]), "calibration failed").
let cal_id as Int be Conversion.expect_int(cal["id"]).

let und as ImageHandle be VisionCam.undistort(c0, cal_id).
assert(und.width == 640 and und.height == 480, "undistort failed").

let ar_img as ImageHandle be Image.load("tests/fixtures/aruco.png").
let ar as Map[Any, Any] be Geometry.detect_markers(ar_img, "4x4_50").
assert(Conversion.expect_int(ar["count"]) == 2, "expected 2 ArUco markers").

Image.release_all().
print("vision_track_test ok").
