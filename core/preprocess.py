import cv2

def preprocess_frame(frame):
    blur = cv2.GaussianBlur(frame, (5, 5), 0)
    return blur
