import numpy as np

class ConfidenceCalculator:

    @staticmethod
    def cosine_similarity(v1, v2):
        return np.dot(v1, v2) / (
            np.linalg.norm(v1) * np.linalg.norm(v2)
        )

    def calculate(self, embedding, cluster_embeddings):

        scores = []

        for emb in cluster_embeddings:

            if np.array_equal(embedding, emb):
                continue

            score = self.cosine_similarity(embedding, emb)
            scores.append(score)

        if len(scores) == 0:
            return 100.0

        avg = sum(scores) / len(scores)
        confidence = 85 + (avg * 15)
        return round(min(confidence, 99.99), 2)