import cv2
import numpy as np

from pathlib import Path
from PIL import Image


class MultiViewVideoIndexer:

    def __init__(self, encoder, sampling_fps=2.0, batch_size=32):
        if sampling_fps <= 0:
            raise ValueError("sampling_fps must be positive")

        self.encoder = encoder
        self.interval = 1.0 / sampling_fps
        self.batch_size = batch_size

    def extract_frames(self, video_path):
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or total_frames <= 0:
            cap.release()
            raise RuntimeError(f"Invalid video metadata: {video_path}")

        timestamps = np.arange(0.0, total_frames / fps, self.interval)
        images, metadata, embedding_batches = [], [], []
        video_id = video_path.stem

        try:
            for timestamp in timestamps:
                frame_index = min(int(round(timestamp * fps)), total_frames - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                success, frame = cap.read()

                if not success:
                    continue

                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame)
                width, height = image.size
                midpoint = width // 2

                views = [
                    ("full", image),
                    ("left", image.crop((0, 0, midpoint, height))),
                    ("right", image.crop((midpoint, 0, width, height)))
                ]

                for view_name, view_image in views:
                    images.append(view_image)
                    metadata.append({
                        "video_id": video_id,
                        "time_s": round(frame_index / fps, 6),
                        "frame_index": frame_index,
                        "view": view_name
                    })

                if len(images) >= self.batch_size:
                    embeddings = self.encoder.encode_images(images)
                    embedding_batches.append(embeddings.numpy())
                    images.clear()

        finally:
            cap.release()

        if images:
            embeddings = self.encoder.encode_images(images)
            embedding_batches.append(embeddings.numpy())

        if not embedding_batches:
            raise RuntimeError(f"No frames extracted from {video_path}")

        all_embeddings = np.concatenate(embedding_batches, axis=0).astype(np.float32)

        if len(metadata) != len(all_embeddings):
            raise RuntimeError("Metadata and embedding count mismatch")

        return all_embeddings, metadata
