#!/usr/bin/env python3
"""Generate deterministic real test fixtures for POORIA Vision tests & examples.

Creates:
  tests/fixtures/scene.png         - rich textured scene with shapes & text
  tests/fixtures/scene_shifted.png - translated scene for optical flow / feature matching
  tests/fixtures/document.png      - perspective-tilted white document on dark desk
  tests/fixtures/aruco.png         - composite image with ArUco 4x4_50 markers (IDs 7 & 19)
  tests/fixtures/qr.png            - real scannable QR code ("POORIA-VISION-0.1.0")
  tests/fixtures/ocr_doc.png       - clean high-contrast printed text for real offline OCR
  tests/fixtures/hand_mask.png     - crisp synthetic 5-finger open palm binary silhouette
  tests/fixtures/motion_video.avi  - 12-frame MJPG video with moving white square
  tests/fixtures/chess_0..3.png    - 4 perspective views of a 9x6 inner-corner chessboard
  tests/fixtures/tiny_det.onnx     - valid minimal ONNX model returning YOLO-like (1, 6, 4) tensor
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np


def make_scene(out_dir: str) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    img = np.full((480, 640, 3), (38, 44, 56), dtype=np.uint8)
    # Add fine grid & textured rectangles for real ORB/SIFT keypoints
    for x in range(20, 640, 40):
        cv2.line(img, (x, 0), (x, 480), (55, 62, 78), 1)
    for y in range(20, 480, 40):
        cv2.line(img, (0, y), (640, y), (55, 62, 78), 1)
    cv2.rectangle(img, (60, 70), (220, 230), (60, 180, 240), -1)
    cv2.rectangle(img, (60, 70), (220, 230), (255, 255, 255), 3)
    cv2.circle(img, (420, 180), 75, (80, 220, 120), -1)
    cv2.circle(img, (420, 180), 75, (20, 60, 30), 4)
    cv2.putText(img, "POORIA", (85, 165), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
    cv2.putText(img, "VISION", (320, 340), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (240, 240, 240), 4)
    # High-contrast checkerboard patch for strong corners
    for r in range(6):
        for c in range(6):
            color = (245, 245, 245) if (r + c) % 2 == 0 else (20, 20, 25)
            cv2.rectangle(img, (90 + c * 22, 290 + r * 22), (90 + (c + 1) * 22, 290 + (r + 1) * 22), color, -1)
    noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
    scene = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    mat = np.float32([[1, 0, 12], [0, 1, 6]])
    shifted = cv2.warpAffine(scene, mat, (640, 480))
    cv2.imwrite(os.path.join(out_dir, "scene.png"), scene)
    cv2.imwrite(os.path.join(out_dir, "scene_shifted.png"), shifted)
    return scene, shifted


def make_document(out_dir: str) -> None:
    doc = np.full((520, 380, 3), 245, dtype=np.uint8)
    cv2.putText(doc, "POORIA VISION", (36, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (20, 20, 20), 3)
    cv2.line(doc, (36, 95), (344, 95), (40, 40, 40), 2)
    for i, line in enumerate(["INVOICE 2026-12", "ITEM: OPENCV CORE", "STATUS: LOCAL ONLY", "TOTAL: 0.00"]):
        cv2.putText(doc, line, (36, 155 + i * 60), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2)

    canvas = np.full((640, 640, 3), (32, 36, 42), dtype=np.uint8)
    src = np.float32([[0, 0], [379, 0], [379, 519], [0, 519]])
    dst = np.float32([[135, 72], [510, 118], [548, 565], [96, 530]])
    hmat = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(doc, hmat, (640, 640))
    mask = cv2.warpPerspective(np.full((520, 380), 255, dtype=np.uint8), hmat, (640, 640))
    canvas[mask > 0] = warped[mask > 0]
    cv2.imwrite(os.path.join(out_dir, "document.png"), canvas)


def make_aruco(out_dir: str) -> None:
    canvas = np.full((480, 640), 240, dtype=np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m1 = cv2.aruco.generateImageMarker(d, 7, 160)
    m2 = cv2.aruco.generateImageMarker(d, 19, 160)
    canvas[100:260, 80:240] = m1
    canvas[180:340, 380:540] = m2
    cv2.imwrite(os.path.join(out_dir, "aruco.png"), canvas)


def make_qr(out_dir: str) -> None:
    try:
        import qrcode
        qr = qrcode.QRCode(box_size=8, border=4)
        qr.add_data("POORIA-VISION-0.1.0")
        qr.make(fit=True)
        arr = np.array(qr.make_image(fill_color="black", back_color="white").convert("RGB"), dtype=np.uint8)
        cv2.imwrite(os.path.join(out_dir, "qr.png"), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    except ImportError:
        print("WARN: qrcode package missing, skipping qr.png", file=sys.stderr)


def make_ocr_doc(out_dir: str) -> None:
    img = np.full((260, 640, 3), 255, dtype=np.uint8)
    cv2.putText(img, "POORIA VISION", (40, 95), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, "LOCAL OPENCV OCR 2026", (40, 185), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.imwrite(os.path.join(out_dir, "ocr_doc.png"), img)


def make_hand_mask(out_dir: str) -> None:
    mask = np.zeros((420, 420), dtype=np.uint8)
    # Palm center
    cv2.ellipse(mask, (210, 270), (68, 76), 0, 0, 360, 255, -1)
    # 5 spread fingers producing crisp convexity defects
    fingers = [
        ((155, 250), (92, 188), 20),
        ((172, 215), (140, 92), 18),
        ((208, 200), (208, 62), 19),
        ((244, 210), (268, 86), 18),
        ((268, 240), (324, 152), 16),
    ]
    for p1, p2, r in fingers:
        cv2.line(mask, p1, p2, 255, r * 2)
        cv2.circle(mask, p2, r, 255, -1)
    cv2.imwrite(os.path.join(out_dir, "hand_mask.png"), mask)


def make_video(out_dir: str) -> None:
    path = os.path.join(out_dir, "motion_video.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (320, 240))
    for i in range(12):
        frame = np.full((240, 320, 3), (30, 35, 45), dtype=np.uint8)
        x = 20 + i * 20
        y = 80
        cv2.rectangle(frame, (x, y), (x + 56, y + 56), (255, 255, 255), -1)
        cv2.putText(frame, f"F{i}", (x + 8, y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
        writer.write(frame)
    writer.release()


def make_chessboards(out_dir: str) -> None:
    # 9x6 inner corners => 10x7 squares
    sq = 32
    board = np.full((7 * sq, 10 * sq), 255, dtype=np.uint8)
    for r in range(7):
        for c in range(10):
            if (r + c) % 2 == 0:
                board[r * sq : (r + 1) * sq, c * sq : (c + 1) * sq] = 0
    board = cv2.copyMakeBorder(board, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    h, w = board.shape
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dsts = [
        np.float32([[60, 50], [540, 70], [520, 420], [80, 400]]),
        np.float32([[80, 70], [520, 50], [550, 400], [50, 420]]),
        np.float32([[50, 60], [500, 90], [530, 430], [90, 390]]),
        np.float32([[100, 55], [560, 80], [510, 415], [70, 430]]),
    ]
    for i, dst in enumerate(dsts):
        mat = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(board, mat, (640, 480), borderValue=255)
        cv2.imwrite(os.path.join(out_dir, f"chess_{i}.png"), warped)


def make_tiny_onnx(out_dir: str) -> None:
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError:
        print("WARN: onnx package missing, skipping tiny_det.onnx", file=sys.stderr)
        return

    # Valid ONNX graph: reduces image mean brightness via GlobalAveragePool and adds constant
    # detection proposals of shape (1, 2, 6): [x1, y1, x2, y2, score, class_id]
    inp = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])
    out = helper.make_tensor_value_info("detections", TensorProto.FLOAT, [1, 2, 6])

    # Fixed tiny proposal tensor (deterministic test model — explicitly named tiny_det.onnx)
    # Scores are modulated by real input pixel mean so inference genuinely depends on input tensor.
    base = np.array(
        [
            [[8.0, 10.0, 36.0, 44.0, 0.4, 0.0],
             [30.0, 20.0, 58.0, 54.0, 0.1, 1.0]],
        ],
        dtype=np.float32,
    )
    weight = np.array(
        [
            [[0.0, 0.0, 0.0, 0.0, 0.5, 0.0],
             [0.0, 0.0, 0.0, 0.0, 0.05, 0.0]],
        ],
        dtype=np.float32,
    )
    base_init = numpy_helper.from_array(base, name="base_det")
    weight_init = numpy_helper.from_array(weight, name="score_w")

    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean_val"], keepdims=0),
        helper.make_node("Mul", ["mean_val", "score_w"], ["score_delta"]),
        helper.make_node("Add", ["base_det", "score_delta"], ["detections"]),
    ]
    graph = helper.make_graph(nodes, "pooria_vision_test_det", [inp], [out], [base_init, weight_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, os.path.join(out_dir, "tiny_det.onnx"))


def main() -> int:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures"
    os.makedirs(out_dir, exist_ok=True)
    make_scene(out_dir)
    make_document(out_dir)
    make_aruco(out_dir)
    make_qr(out_dir)
    make_ocr_doc(out_dir)
    make_hand_mask(out_dir)
    make_video(out_dir)
    make_chessboards(out_dir)
    make_tiny_onnx(out_dir)
    print(f"Generated test fixtures in {out_dir}:")
    for fn in sorted(os.listdir(out_dir)):
        print(f"  {fn} ({os.path.getsize(os.path.join(out_dir, fn))} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
