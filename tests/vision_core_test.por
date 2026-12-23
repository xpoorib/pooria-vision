# POORIA end-to-end tests: Vision, Image, Filter, Segment
use Vision.
use Image.
use Filter.
use Segment.
use Conversion.

assert(Vision.ping(), "vision worker ping failed").
assert(Vision.local_only(), "local_only must default to true").

let img as ImageHandle be Image.load("tests/fixtures/scene.png").
assert(img.width == 640 and img.height == 480 and img.channels == 3, "unexpected scene dimensions").

let small as ImageHandle be Image.resize(img, 160, 120).
assert(small.width == 160 and small.height == 120, "resize failed").

let crop_img as ImageHandle be Image.crop(img, 10, 20, 100, 80).
assert(crop_img.width == 100 and crop_img.height == 80, "crop failed").

let gray as ImageHandle be Image.convert_color(small, "bgr2gray").
assert(gray.channels == 1, "bgr2gray should have 1 channel").

let blurred as ImageHandle be Filter.gaussian_blur(gray, 5, 1.0).
let canny as ImageHandle be Filter.canny(blurred, 50.0, 150.0).
assert(canny.width == 160 and canny.height == 120, "canny dimensions mismatch").

let kernel as List[Any] be [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]].
let conv as ImageHandle be Filter.convolve(small, kernel, false).
assert(conv.channels == 3, "convolve failed").

let otsu as Map[Any, Any] be Segment.otsu(gray, false).
assert(Conversion.expect_num(otsu["threshold"]) > 0.0, "otsu threshold invalid").
let mask as ImageHandle be Image.wrap(otsu).
let cnts as Map[Any, Any] be Segment.contours(mask, 20.0, 0.02).
assert(Conversion.expect_int(cnts["count"]) >= 1, "expected >= 1 contour").

let km as Map[Any, Any] be Segment.kmeans(small, 3, 2).
assert(Conversion.expect_int(km["k"]) == 3, "kmeans k mismatch").

let ssim_self as Num be Image.ssim(small, small).
assert(ssim_self > 0.999, "ssim(self, self) must be ~1.0").

Image.release_all().
print("vision_core_test ok").
