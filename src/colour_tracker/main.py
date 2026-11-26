# import the necessary packages
import argparse
import sys
import time
from collections import deque
from os import path

import cv2
import imutils
import numpy as np
import yaml

from colour_range import (
    BLACK,
    BLUE,
    GREEN,
    ORANGE,
    PURPLE,
    RED,
    WHITE,
    YELLOW,
    ColourRange,
)

CONFIG_FILE = "config.yaml"

WIN_NAME = "Frame"
MIN_RADIUS = 10

COLOUR_MAP = {
    "red": RED,
    "blue": BLUE,
    "yellow": YELLOW,
    "green": GREEN,
    "orange": ORANGE,
    "white": WHITE,
    "black": BLACK,
    "purple": PURPLE,
}

TRACE_COLOUR = (0, 0, 255)
CIRCLE_COLOUR = (0, 255, 255)

# construct the argument parse and parse the arguments
ap = argparse.ArgumentParser()

ap.add_argument("-v", "--video", default="", help="Path to the (optional) video file.")

ap.add_argument(
    "-tl",
    "--trace-length",
    type=int,
    default=64,
    help="max trace size",
)

ap.add_argument(
    "-ht",
    "--hide-trace",
    action=argparse.BooleanOptionalAction,
)

ap.add_argument(
    "-hc",
    "--hide-circle",
    action=argparse.BooleanOptionalAction,
)

ap.add_argument(
    "-c",
    "--colour",
    default="",
    choices=COLOUR_MAP.keys(),
    help="The colour to track from the predefined options.",
)

args = vars(ap.parse_args())

if args.get("colour"):
    colour = COLOUR_MAP[args.get("colour")]
elif path.exists(CONFIG_FILE):
    with open(CONFIG_FILE, "r") as f:
        colour = yaml.safe_load(f)
    colour = ColourRange(tuple(colour["lower"]), tuple(colour["upper"]))
else:
    print("Unable to run. No config file and no predefined colour chosen.")
    sys.exit()

# list of tracked points
pts = deque(maxlen=args["trace_length"])

# if a video path was not supplied, grab the reference
# to the webcam
if not args.get("video"):
    vs = cv2.VideoCapture(0)
    vs.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    vs.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# otherwise, grab a reference to the video file
else:
    vs = cv2.VideoCapture(args["video"])

# allow the camera or video file to warm up
time.sleep(2.0)


# keep looping
while True:
    # grab the current frame
    frame = vs.read()

    # handle the frame from VideoCapture or VideoStream
    frame = frame[1] if not args.get("video") else frame

    # if we are viewing a video and we did not grab a frame,
    # then we have reached the end of the video
    if frame is None:
        break

    # resize the frame, blur it, and convert it to the HSV
    # color space
    # frame = imutils.resize(frame, width=600)
    blurred = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # construct a mask for the color "green", then perform
    # a series of dilations and erosions to remove any small
    # blobs left in the mask
    mask = cv2.inRange(hsv, colour.lower, colour.upper)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    # find contours in the mask and initialize the current
    # (x, y) center of the ball
    cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    center = None

    # only proceed if at least one contour was found
    if len(cnts) > 0:
        # find the largest contour in the mask, then use
        # it to compute the minimum enclosing circle and
        # centroid
        c = max(cnts, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(c)
        M = cv2.moments(c)
        center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

        # only proceed if the radius meets a minimum size
        if radius > MIN_RADIUS:
            # draw the circle and centroid on the frame,
            # then update the list of tracked points
            if not args["hide_circle"]:
                cv2.circle(frame, (int(x), int(y)), int(radius), CIRCLE_COLOUR, 2)

            if not args["hide_trace"]:
                cv2.circle(frame, center, 5, TRACE_COLOUR, -1)

            # update the points queue
            pts.appendleft(center)

    # loop over the set of tracked points
    if not args["hide_trace"]:
        for i in range(1, len(pts)):
            # if either of the tracked points are None, ignore
            # them
            if pts[i - 1] is None or pts[i] is None:
                continue

            # otherwise, compute the thickness of the line and
            # draw the connecting lines
            thickness = int(np.sqrt(args["trace_length"] / float(i + 1)) * 2.5)
            cv2.line(frame, pts[i - 1], pts[i], TRACE_COLOUR, thickness)

    # show the frame to our screen
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(WIN_NAME, frame)
    key = cv2.waitKey(1) & 0xFF

    # if the 'q' key is pressed, stop the loop
    if key == ord("q"):
        break


# release the video
if args.get("video"):
    vs.release()

# close all windows
cv2.destroyAllWindows()
