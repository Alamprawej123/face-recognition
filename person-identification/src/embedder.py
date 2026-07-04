import cv2
import numpy as np

from src.detector import FaceDetector

detector = FaceDetector()

class FaceEmbedder:

    def get_embedding(self,image_path):

        image = cv2.imread(image_path)

        if image is None:
            return None,None

        faces = detector.detect(image)

        if len(faces)==0:
            return None,None

        face = max(
            faces,
            key=lambda x:(x.bbox[2]-x.bbox[0])
        )

        embedding = np.array(face.embedding)

        embedding = embedding / np.linalg.norm(embedding)

        return embedding,face.bbox