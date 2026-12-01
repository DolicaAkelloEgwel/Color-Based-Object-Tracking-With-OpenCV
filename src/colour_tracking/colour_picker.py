import cv2
import numpy as np
import yaml

HSV_MIN = 0
HUE_MAX = 179
SV_MAX = 255

HUE_TOLERANCE = SATURATION_TOLERANCE = 10
VALUE_TOLERANCE = 40

WIN_NAME = "image"

vs = cv2.VideoCapture(0)


def _wrap_hue(hue: int, change: int) -> np.uint8:
    """Wraps hue value around the valid HSV hue range.

    Args:
        hue (int): The original hue value.
        change (int): The amount by which the hue is changed.

    Returns:
        np.uint8: The adjusted the hue value wrapped to the valid hue range.
    """
    return np.uint8((hue + change) % HUE_MAX)


def _clamp_sv(channel: int, change: int) -> np.uint8:
    """Adjust a saturation or value channel, clamping to valid HSV bounds.

    Args:
        channel (int): The original saturation or value channel.
        change (int): The amount by which the channel is changed.

    Returns:
        np.uint8: The adjusted channel constrained to the range 0-255.
    """
    adjusted = channel + change

    if adjusted < HSV_MIN:
        return np.uint8(0)
    if adjusted > SV_MAX:
        return np.uint8(SV_MAX)
    return np.uint8(adjusted)


def main():

    def save_hsv_at_point(
        event: int, x: int, y: int, flags: int, params: object
    ) -> None:
        """Saves a HSV colour range based on a user clicking a point in the
        webcam image.

        Args:
            event (int): OpenCV mouse event that triggers callback.
            x (int): The x-coordinate of the selected pixel.
            y (int): The y-coordinate of the selected pixel.
            flags (int): Unused OpenCV event flags.
            params (object): Unused additional OpenCV data.
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            image_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hue, sat, val = [int(channel) for channel in image_hsv[y, x]]

            lower = [
                _wrap_hue(hue, -HUE_TOLERANCE),
                _clamp_sv(sat, -SATURATION_TOLERANCE),
                _clamp_sv(val, -VALUE_TOLERANCE),
            ]
            upper = [
                _wrap_hue(hue, HUE_TOLERANCE),
                _clamp_sv(sat, SATURATION_TOLERANCE),
                _clamp_sv(val, VALUE_TOLERANCE),
            ]

            image_mask = cv2.inRange(image_hsv, np.array(lower), np.array(upper))
            cv2.imshow("mask", image_mask)

            hsv_range = {
                "upper": [int(channel) for channel in upper],
                "lower": [int(channel) for channel in lower],
            }

            with open("config.yaml", "w") as f:
                yaml.dump(hsv_range, f)

            print("Saved the HSV range to config.yaml:", hsv_range)

    while True:
        _, frame = vs.read()
        if frame is None:
            break

        cv2.namedWindow(WIN_NAME)
        cv2.setMouseCallback(WIN_NAME, save_hsv_at_point)
        cv2.imshow(WIN_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cv2.destroyAllWindows()
