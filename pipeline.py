class FaceBlurPipeline:
    def __init__(self, detector, processor):
        self.detector = detector
        self.processor = processor

    def process(self, frame):
        faces = self.detector.detect_faces(frame)
        return self.processor.apply_blur(frame, faces)