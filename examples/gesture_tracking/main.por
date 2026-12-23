# POORIA Vision example: Gesture Analysis & Optical Flow Tracking
use Vision.
use Image.
use Feature.
use Detect.
use Conversion.

# 1. Explicit classical convexity-defect hand gesture analysis
let mask as ImageHandle be Image.load_mode("tests/fixtures/hand_mask.png", "gray").
let hand_res as Map[Any, Any] be Detect.hands(mask, {"method": "contour_heuristic", "is_mask": true, "min_area": 500.0}).
print("Hand method: " + Conversion.expect_text(hand_res["method"]) + " (ml_landmarks=" + to_text(hand_res["ml_landmarks"]) + ")").
if Conversion.expect_int(hand_res["count"]) > 0 then
  let hands as List[Any] be Conversion.expect_list(hand_res["hands"]).
  let h0 as Map[Any, Any] be Conversion.expect_map(hands[0]).
  print("Detected gesture: " + Conversion.expect_text(h0["gesture"]) + ", estimated_fingers=" + to_text(h0["estimated_fingers"])).
end

# 2. Sparse Lucas-Kanade optical flow between two frames (known +12, +6 px shift)
let f1 as ImageHandle be Image.load("tests/fixtures/scene.png").
let f2 as ImageHandle be Image.load("tests/fixtures/scene_shifted.png").
let flow as Map[Any, Any] be Feature.optical_flow_sparse(f1, f2, 100).
print("Tracked points: " + to_text(flow["count"])).
print("Mean displacement: dx=" + to_text(flow["mean_dx"]) + ", dy=" + to_text(flow["mean_dy"])).

# 3. Frame-differencing motion detection
let motion as Map[Any, Any] be Feature.motion_detect(f1, f2, 25.0, 200.0).
print("Motion detected=" + to_text(motion["detected"]) + " regions=" + to_text(motion["region_count"])).

Image.release_all().
