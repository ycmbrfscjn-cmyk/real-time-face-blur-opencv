import cv2

class DnnFaceDetector:
    def __init__(self, proto_path, model_path, conf_threshold=0.5):
        self.net = cv2.dnn.readNetFromCaffe(proto_path, model_path)
        self.conf_threshold = conf_threshold

    def detect_faces(self, frame):
        (h, w) = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )

        self.net.setInput(blob)
        detections = self.net.forward()

        faces = []

        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > self.conf_threshold:
                box = detections[0, 0, i, 3:7] * [w, h, w, h]
                (x1, y1, x2, y2) = box.astype("int")
                faces.append((x1, y1, x2 - x1, y2 - y1))

        return faces
        