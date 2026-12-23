# POORIA Vision example: Core Image Processing Pipeline
use Vision.
use Image.
use Filter.
use Segment.
use Files.
use Conversion.

let input_path as Text be "tests/fixtures/scene.png".
let out_dir as Text be "examples/image_processing/output".
Files.mkdir(out_dir).

let src as ImageHandle be Image.load(input_path).
print("Loaded: " + to_text(src.width) + "x" + to_text(src.height) + "x" + to_text(src.channels)).

let small as ImageHandle be Image.resize(src, 320, 240).
let roi as ImageHandle be Image.crop(src, 50, 60, 200, 200).
let gray as ImageHandle be Image.convert_color(src, "bgr2gray").
let blurred as ImageHandle be Filter.gaussian_blur(gray, 5, 1.2).
let sharpened as ImageHandle be Filter.sharpen(small, 1.0).
let edges as ImageHandle be Filter.canny(blurred, 50.0, 150.0).
let sobel as ImageHandle be Filter.sobel(gray, 1, 1, 3).

# Custom 3x3 box-blur convolution kernel
let kernel as List[Any] be [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]].
let conv as ImageHandle be Filter.convolve(small, kernel, true).

# Otsu thresholding & K-means segmentation
let otsu_res as Map[Any, Any] be Segment.otsu(gray, false).
let otsu_mask as ImageHandle be Image.wrap(otsu_res).
let km_res as Map[Any, Any] be Segment.kmeans(small, 4, 3).
let km_img as ImageHandle be Image.wrap(km_res).

print("Otsu threshold: " + to_text(otsu_res["threshold"])).
print("K-means compactness: " + to_text(km_res["compactness"])).
print("SSIM(small, conv): " + to_text(Image.ssim(small, conv))).
print("PSNR(small, conv): " + to_text(Image.psnr(small, conv)) + " dB").

Image.save(roi, out_dir + "/crop.png").
Image.save(edges, out_dir + "/edges.png").
Image.save(sobel, out_dir + "/sobel.png").
Image.save(sharpened, out_dir + "/sharpened.png").
Image.save(otsu_mask, out_dir + "/otsu.png").
Image.save(km_img, out_dir + "/kmeans.png").

Image.release_all().
print("Saved outputs to " + out_dir).
