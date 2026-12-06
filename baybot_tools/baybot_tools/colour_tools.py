"""colour_tools.py - plain OpenCV helpers for finding coloured things in an image.

No ROS in this file, so it can be tested on its own (see test/test_colour_tools.py).

How it works:
  1. Convert the camera image from BGR to HSV. HSV separates the colour itself
     (hue) from how strong it is (saturation) and how bright it is (value),
     so shading on a sphere changes V but hardly changes H.
  2. Keep only pixels whose H, S and V lie inside a range -> a black/white mask.
  3. Find the largest white blob in the mask and report where it is.

OpenCV hue runs 0-179 (degrees / 2). Ranges below were worked out from the
colours in the assessment_bay world:
  yellow strip  RGB (1.0, 0.8, 0.0)  -> hue ~ 24
  large sphere  RGB (0.1, 0.3, 0.9)  -> hue ~ 112, saturation ~ 227
  small sphere  RGB (0.9, 0.1, 0.1)  -> hue ~ 0 (red wraps round: 0-10 and 170-179)
  cylinder      RGB (0.1, 0.7, 0.2)  -> hue ~ 63
  start pad     RGB (0.55, 0.7, 0.95)-> hue ~ 108 but saturation only ~ 107,
                                        so min saturation 150 keeps it out of 'blue'
Grey walls, pillars and floor have saturation near 0 and never match.
"""
import cv2
import numpy as np

# Each colour is a list of (lower HSV, upper HSV) ranges; red needs two
COLOUR_RANGES = {
    'yellow': [((15, 120, 80), (35, 255, 255))],
    'blue': [((100, 150, 40), (130, 255, 255))],
    'red': [((0, 150, 40), (10, 255, 255)), ((170, 150, 40), (179, 255, 255))],
    'green': [((45, 120, 40), (85, 255, 255))],
}


def colour_mask(bgr_image, colour):
    """Return a mask (uint8, 255 = match) of the pixels that have the given colour.

    bgr_image: H x W x 3 image in OpenCV's BGR order.
    colour:    a key of COLOUR_RANGES, e.g. 'yellow'.
    """
    if colour not in COLOUR_RANGES:
        raise ValueError(f'Unknown colour {colour!r}; choose from {sorted(COLOUR_RANGES)}')
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in COLOUR_RANGES[colour]:
        mask |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    # "Opening" removes single stray pixels so noise is not mistaken for an object
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def largest_blob(mask, min_area=150):
    """Find the biggest white region in a mask.

    Returns a dict with the blob's centre (cx, cy), area and bounding box
    (x, y, w, h) in pixels, or None if nothing is at least min_area pixels.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(biggest)
    if area < min_area:
        return None
    moments = cv2.moments(biggest)
    if moments['m00'] == 0:
        return None
    x, y, w, h = cv2.boundingRect(biggest)
    return {
        'cx': moments['m10'] / moments['m00'],
        'cy': moments['m01'] / moments['m00'],
        'area': area,
        'bbox': (x, y, w, h),
        'contour': biggest,
    }


def whole_mask_blob(mask, min_area=150):
    """Treat ALL matching pixels as one target, even if they are in separate pieces.

    Used for the bay strip: when an object in the pusher hides the middle of the
    strip, the two visible ends are still one strip and their joint centre stays
    in the middle. largest_blob would pick one end and steer the robot sideways.
    Returns the same kind of dict as largest_blob, or None.
    """
    area = float(cv2.countNonZero(mask))
    if area < min_area:
        return None
    moments = cv2.moments(mask, binaryImage=True)
    points = cv2.findNonZero(mask)
    x, y, w, h = cv2.boundingRect(points)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return {
        'cx': moments['m10'] / moments['m00'],
        'cy': moments['m01'] / moments['m00'],
        'area': area,
        'bbox': (x, y, w, h),
        'contour': max(contours, key=cv2.contourArea),
    }


def describe_blob(blob, width, height):
    """Turn a blob in pixels into three numbers that do not depend on image size.

    offset  -1 (far left) .. 0 (centre) .. +1 (far right)
    row      0 (top of image) .. 1 (bottom), at the blob's centre. For something
             on the floor, a bigger row means closer to the robot.
    size     fraction of the image the blob covers, 0 .. 1
    """
    offset = (blob['cx'] - width / 2.0) / (width / 2.0)
    row = blob['cy'] / float(height)
    size = blob['area'] / float(width * height)
    return offset, row, size


def draw_blob(bgr_image, blob, label):
    """Return a copy of the image with the blob outlined, for the debug view."""
    out = bgr_image.copy()
    height, width = out.shape[:2]
    # centre line of the image, to see how far off-centre the target is
    cv2.line(out, (width // 2, 0), (width // 2, height), (255, 255, 255), 1)
    if blob is not None:
        cv2.drawContours(out, [blob['contour']], -1, (255, 0, 255), 2)
        cv2.circle(out, (int(blob['cx']), int(blob['cy'])), 5, (255, 0, 255), -1)
        cv2.putText(out, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    else:
        cv2.putText(out, f'{label}: not seen', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return out