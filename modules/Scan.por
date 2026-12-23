# Scan: QR code & barcode scanning/generation and offline OCR (RapidOCR ONNX).

use Vision.
use Image.

function capabilities() as Map[Any, Any]
  return Vision.call_op("scan.capabilities", {}).
end

function decode_qr(img as ImageHandle) as Map[Any, Any]
  return Vision.call_op("scan.qr_decode", {"image_id": img.id, "multi": true}).
end

function generate_qr(data as Text, box_size as Int, border as Int) as ImageHandle
  return Image.wrap(Vision.call_op("scan.qr_generate", {
    "data": data, "box_size": box_size, "border": border
  })).
end

function decode_barcodes(img as ImageHandle) as Map[Any, Any]
  return Vision.call_op("scan.barcode_decode", {"image_id": img.id}).
end

function ocr_text(img as ImageHandle, min_score as Num) as Map[Any, Any]
  return Vision.call_op("scan.ocr_text", {"image_id": img.id, "min_score": min_score}).
end
