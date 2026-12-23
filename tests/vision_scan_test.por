# POORIA end-to-end tests: Geometry, document scan, QR, offline OCR
use Vision.
use Image.
use Geometry.
use Scan.
use Conversion.

let doc as ImageHandle be Image.load("tests/fixtures/document.png").
let quad as Map[Any, Any] be Geometry.detect_document_quad(doc, 50.0, 150.0, 0.1).
assert(Conversion.expect_bool(quad["found"]), "document quad not found").
let rect as ImageHandle be Geometry.four_point_transform(doc, Conversion.expect_list(quad["points"])).
assert(rect.width > 200 and rect.height > 200, "rectified doc too small").

let qr_img as ImageHandle be Image.load("tests/fixtures/qr.png").
let qr_res as Map[Any, Any] be Scan.decode_qr(qr_img).
assert(Conversion.expect_int(qr_res["count"]) == 1, "expected 1 QR code").
let qr_codes as List[Any] be Conversion.expect_list(qr_res["codes"]).
let first_qr as Map[Any, Any] be Conversion.expect_map(qr_codes[0]).
assert(Conversion.expect_text(first_qr["data"]) == "POORIA-VISION-0.1.0", "QR payload mismatch").

let ocr_img as ImageHandle be Image.load("tests/fixtures/ocr_doc.png").
let ocr as Map[Any, Any] be Scan.ocr_text(ocr_img, 0.3).
assert(Conversion.expect_bool(ocr["offline"]), "OCR must run offline").
assert(Conversion.expect_int(ocr["count"]) >= 1, "expected OCR text lines").

Image.release_all().
print("vision_scan_test ok").
