#!/usr/bin/env python3
"""Optional downloader for appropriately licensed pretrained vision models.

All models are downloaded locally into ./models/ ONLY when explicitly run by
the developer. Nothing is fetched at runtime during camera/image processing.
Every downloaded file is verified by SHA-256 checksum when known.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

MODELS = {
    "yunet": {
        "filename": "face_detection_yunet_2023mar.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "license": "MIT (OpenCV Zoo / libfacedetection)",
        "purpose": "Face detection with 5 landmarks (NO identity recognition)",
        "sha256": None,  # Recorded after first download & manual audit in docs/MODELS.md
    },
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download optional licensed pretrained models")
    parser.add_argument("models", nargs="*", help="Model keys to fetch (default: list available)")
    parser.add_argument("--dest", default="models", help="Target directory")
    parser.add_argument("--list", action="store_true", help="List available models")
    args = parser.parse_args()

    if args.list or not args.models:
        print("Available optional pretrained models:")
        for key, meta in MODELS.items():
            print(f"  {key:10s}  {meta['filename']}  [{meta['license']}]  - {meta['purpose']}")
        print("\nNote: Haar face cascades and PP-OCR (RapidOCR) are bundled by OpenCV/rapidocr-onnxruntime.")
        return 0

    os.makedirs(args.dest, exist_ok=True)
    for key in args.models:
        if key not in MODELS:
            print(f"Unknown model '{key}'. Available: {', '.join(MODELS)}", file=sys.stderr)
            return 1
        meta = MODELS[key]
        out_path = os.path.join(args.dest, meta["filename"])
        if os.path.isfile(out_path):
            print(f"Already exists: {out_path} (sha256={sha256_file(out_path)})")
            continue
        print(f"Downloading {meta['filename']} ({meta['license']})...")
        urllib.request.urlretrieve(meta["url"], out_path)
        digest = sha256_file(out_path)
        if meta["sha256"] and digest != meta["sha256"]:
            os.remove(out_path)
            print(f"SHA-256 mismatch for {meta['filename']}: got {digest}", file=sys.stderr)
            return 1
        print(f"Saved {out_path} (size={os.path.getsize(out_path)} bytes, sha256={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
