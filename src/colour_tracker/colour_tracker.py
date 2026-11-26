from typing import NamedTuple

import cv2
import imutils
import numpy as np


class ColouredObject(NamedTuple):
    x: int
    y: int
    radius: int


def _contour_to_coloured_object(cnt: np.ndarray) -> ColouredObject:
    _, radius = cv2.minEnclosingCircle(cnt)
    M = cv2.moments(cnt)
    x_centre = int(M["m10"] / M["m00"])
    y_center = int(M["m01"] / M["m00"])

    return ColouredObject(x_centre, y_center, radius)


def get_coloured_objects(
    frame: np.ndarray, lower_hsv: tuple[int, int, int], upper_hsv: tuple[int, int, int]
) -> list[ColouredObject]:

    blurred = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # construct a mask for the color "green", then perform
    # a series of dilations and erosions to remove any small
    # blobs left in the mask
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    # find contours in the mask and initialize the current
    # (x, y) center of the ball
    cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    # only proceed if at least one contour was found
    if len(cnts) > 0:
        return [_contour_to_coloured_object(cnt) for cnt in cnts]
    return []


def get_largest_coloured_object(
    frame: np.ndarray, lower_hsv: tuple[int, int, int], upper_hsv: tuple[int, int, int]
) -> ColouredObject:
    coloured_objects = get_coloured_objects(frame, lower_hsv, upper_hsv)
    return max(coloured_objects, key=lambda co: co.radius, default=None)
