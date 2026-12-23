# POORIA Vision example: Document Scanner + QR + Offline OCR
use Vision.
use Image.
use Segment.
use Geometry.
use Scan.
use Files.
use Conversion.

let out_dir as Text be "examples/document_scanner/output".
Files.mkdir(out_dir).

# 1. Detect document quadrilateral and apply 4-point perspective correction
let photo as ImageHandle be Image.load("tests/fixtures/document.png").
let quad as Map[Any, Any] be Geometry.detect_document_quad(photo, 50.0, 150.0, 0.1).
if Conversion.expect_bool(quad["found"]) then
  print("Document quad found! area_ratio=" + to_text(quad["area_ratio"])).
  let pts as List[Any] be Conversion.expect_list(quad["points"]).
  let rectified as ImageHandle be Geometry.four_point_transform(photo, pts).
  let gray as ImageHandle be Image.to_gray(rectified).
  let enhanced as ImageHandle be Segment.adaptive_threshold(gray, "gaussian", 15, 8.0, false).
  Image.save(rectified, out_dir + "/rectified.png").
  Image.save(enhanced, out_dir + "/enhanced.png").
  print("Rectified document size: " + to_text(rectified.width) + "x" + to_text(rectified.height)).
else
  print("Document quad not found").
end

# 2. Scan a real QR code locally
let qr_img as ImageHandle be Image.load("tests/fixtures/qr.png").
let qr_res as Map[Any, Any] be Scan.decode_qr(qr_img).
print("QR codes decoded: " + to_text(qr_res["count"])).
if Conversion.expect_int(qr_res["count"]) > 0 then
  let codes as List[Any] be Conversion.expect_list(qr_res["codes"]).
  let first as Map[Any, Any] be Conversion.expect_map(codes[0]).
  print("QR payload: " + Conversion.expect_text(first["data"])).
end

# 3. Offline OCR using bundled Apache-2.0 PP-OCR ONNX models (RapidOCR)
let ocr_img as ImageHandle be Image.load("tests/fixtures/ocr_doc.png").
let ocr_res as Map[Any, Any] be Scan.ocr_text(ocr_img, 0.3).
print("OCR offline=" + to_text(ocr_res["offline"]) + " lines=" + to_text(ocr_res["count"])).
print("OCR text:\n" + Conversion.expect_text(ocr_res["text"])).

Image.release_all().
