import cv2
import time

from dnn_face_detector import DnnFaceDetector
from blur_processor import BlurProcessor

cap = cv2.VideoCapture(0)

detector = DnnFaceDetector(
    "deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel",
    conf_threshold=0.5
)
processor = BlurProcessor(mode="gaussian")  # başlangıç modu

prev_time = 0
frame_count = 0
DETECT_EVERY_N_FRAMES = 3
last_faces = []

mode_label = "Gaussian"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
    prev_time = current_time

    if frame_count % DETECT_EVERY_N_FRAMES == 0:
        last_faces = detector.detect_faces(frame)

    output = processor.apply_blur(frame, last_faces)

    # Overlay
    cv2.putText(output, f"FPS: {int(fps)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(output, f"Mode: {mode_label} (G/M/B)", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(output, f"Detect every: {DETECT_EVERY_N_FRAMES} frames", (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("DNN Face Blur", output)

    key = cv2.waitKey(1) & 0xFF

    # ESC
    if key == 27:
        break

    # G = Gaussian
    if key in (ord('g'), ord('G')):
        processor.set_mode("gaussian")
        mode_label = "Gaussian"

    # M = Mosaic
    if key in (ord('m'), ord('M')):
        processor.set_mode("mosaic")
        mode_label = "Mosaic"

    # B = Blur OFF
    if key in (ord('b'), ord('B')):
        processor.set_mode("off")
        mode_label = "Off"

cap.release()
cv2.destroyAllWindows()
