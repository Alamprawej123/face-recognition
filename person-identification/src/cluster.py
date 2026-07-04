import numpy as np
from sklearn.cluster import DBSCAN

class FaceCluster:

    def __init__(self,
                 eps=0.45,
                 min_samples=2):

        self.eps = eps
        self.min_samples = min_samples

    def cluster(self, embeddings):

        embeddings = np.array(embeddings)

        model = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric="cosine"
        )

        labels = model.fit_predict(embeddings)

        return labels