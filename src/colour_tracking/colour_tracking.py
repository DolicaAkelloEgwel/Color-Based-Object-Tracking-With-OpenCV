from typing import NamedTuple

import cv2
import imutils
import numpy as np


class ColouredObject(NamedTuple):
    x: int
    y: int
    radius: float


def _contour_to_coloured_object(cnt: np.ndarray) -> ColouredObject:
    """Extracts position and size information from a contour.

    Args:
        cnt (np.ndarray): An OpenCV contour describing a detected region.

    Returns:
        ColouredObject: A representation of the detected coloured object
            containing its centre coordinates and radius.
    """
    _, radius = cv2.minEnclosingCircle(cnt)
    M = cv2.moments(cnt)
    x_centre = int(M["m10"] / M["m00"])
    y_center = int(M["m01"] / M["m00"])

    return ColouredObject(x_centre, y_center, radius)


def get_all_coloured_objects(
    image: np.ndarray, lower_hsv: tuple[int, int, int], upper_hsv: tuple[int, int, int]
) -> list[ColouredObject]:
    """Finds all the objects in the image within a specified HSV colour range.

    Args:
        image (np.ndarray): An image in RGB format.
        lower_hsv (tuple[int, int, int]): The lower HSV bound used for colour
            detection.
        upper_hsv (tuple[int, int, int]): The upper HSV bound used for colour
            detection.

    Returns:
        list[ColouredObject]: A list of detected objects. Each object contains
            the center coordinates and radius. If no objects in the colour
            range are found then an empty list is returned.
    """
    blurred = cv2.GaussianBlur(image, (11, 11), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    return [_contour_to_coloured_object(cnt) for cnt in cnts]


def get_largest_coloured_object(
    image: np.ndarray, lower_hsv: tuple[int, int, int], upper_hsv: tuple[int, int, int]
) -> ColouredObject | None:
    """Finds the largest object in the image within a specified HSV colour
    range.

    Args:
        image (np.ndarray): An image in RGB format.
        lower_hsv (tuple[int, int, int]): The lower HSV bound used for colour
            detection.
        upper_hsv (tuple[int, int, int]): The upper HSV bound used for colour
            detection.

    Returns:
        ColouredObject | None: The largest object matching the specified colour
            range. Returned a ColouredObject with center coordinates and radius
            attributes, or None if no matching objects were found.
    """
    coloured_objects = get_all_coloured_objects(image, lower_hsv, upper_hsv)
    return max(coloured_objects, key=lambda co: co.radius, default=None)
