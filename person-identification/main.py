import os

from config import (
    DATASET_DIR,
    OUTPUT_DIR,
    CSV_FILE,
    DBSCAN_EPS,
    DBSCAN_MIN_SAMPLES
)

from src.embedder import FaceEmbedder
from src.cluster import FaceCluster
from src.confidence import ConfidenceCalculator
from src.report import ReportGenerator
from src.utils import make_folder, copy_image


def main():

    print("=" * 50)
    print("PERSON IDENTIFICATION SYSTEM")
    print("=" * 50)

    make_folder(OUTPUT_DIR)

    embedder = FaceEmbedder()

    clusterer = FaceCluster(
        eps=DBSCAN_EPS,
        min_samples=DBSCAN_MIN_SAMPLES
    )

    confidence = ConfidenceCalculator()

    report = ReportGenerator()

    embeddings = []
    image_paths = []

    print("\nReading Images...\n")

    for file in sorted(os.listdir(DATASET_DIR)):

        if file.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            path = os.path.join(DATASET_DIR, file)

            embedding, bbox = embedder.get_embedding(path)

            if embedding is not None:

                embeddings.append(embedding)
                image_paths.append(path)

                print(f"Loaded : {file}")

            else:

                print(f"No Face : {file}")

    print("\nTotal Faces :", len(embeddings))

    if len(embeddings) == 0:

        print("No faces found.")
        return

    print("\nClustering...")

    labels = clusterer.cluster(embeddings)

    clusters = {}

    for label, emb in zip(labels, embeddings):

        if label not in clusters:
            clusters[label] = []

        clusters[label].append(emb)

    print("\nSaving Results...\n")

    for path, emb, label in zip(
            image_paths,
            embeddings,
            labels):

        score = confidence.calculate(
            emb,
            clusters[label]
        )

        if label == -1:
            folder = "unknown"
        else:
            folder = label

        copy_image(
            path,
            folder,
            OUTPUT_DIR
        )

        report.add(
            os.path.basename(path),
            folder,
            score
        )

        print(f"{os.path.basename(path)} -> {folder} ({round(score,2)}%)")

    report.save(CSV_FILE)

    print("\nDone.")
    print("Output Folder :", OUTPUT_DIR)


if __name__ == "__main__":
    main()