"""A colour name for a detected vehicle, guessed from its pixels.

It just names the most common colour in the middle of the box. Shadow, glare and night make
it unreliable, so it's one attribute among several and never the reason for an alert on its own.
"""

from collections import Counter

import numpy as np

from drone_agent.perception.detector import Box

NAMES = ("black", "white", "silver", "grey", "red", "orange", "brown", "yellow",
         "green", "blue", "purple")

MIN_PIXELS = 16


def vehicle_colour(image: np.ndarray, box: Box) -> str | None:
    """The dominant colour name inside the middle of ``box`` in a BGR image."""
    import cv2

    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    # The middle half skips road, shadow and background at the edges of the box.
    left, right = int(x1 + width * 0.25), int(x2 - width * 0.25)
    top, bottom = int(y1 + height * 0.25), int(y2 - height * 0.25)
    crop = image[max(top, 0) : max(bottom, 0), max(left, 0) : max(right, 0)]
    if crop.shape[0] * crop.shape[1] < MIN_PIXELS:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hue, saturation, value = (hsv[:, i].astype(int) for i in range(3))

    # OpenCV hue runs 0 to 179. Greys are decided by brightness, the rest by hue.
    names = np.select(
        [
            value < 50,
            (saturation < 40) & (value >= 200),
            (saturation < 40) & (value >= 130),
            saturation < 40,
            (hue < 8) | (hue >= 170),
            (hue < 20) & (value < 140),
            hue < 20,
            hue < 35,
            hue < 85,
            hue < 130,
        ],
        ["black", "white", "silver", "grey", "red", "brown", "orange", "yellow", "green", "blue"],
        default="purple",
    )
    return Counter(names.tolist()).most_common(1)[0][0]
