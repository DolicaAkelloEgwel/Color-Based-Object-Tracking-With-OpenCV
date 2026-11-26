import cv2
import numpy as np
import yaml

WIN_NAME = "image"

vs = cv2.VideoCapture(0)


def main():

    def save_hsv_at_point(event, x, y, flags, params):

        if event == cv2.EVENT_LBUTTONDOWN:
            image_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            pixel = image_hsv[y, x]

            upper = [pixel[0] + 10, pixel[1] + 10, pixel[2] + 40]
            lower = [pixel[0] - 10, pixel[1] - 10, pixel[2] - 40]

            image_mask = cv2.inRange(image_hsv, np.array(lower), np.array(upper))
            cv2.imshow("mask", image_mask)

            hsv_range = {
                "upper": [int(val) for val in upper],
                "lower": [int(val) for val in lower],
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
