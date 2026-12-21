
import cv2
import numpy as np
import torch

from pathlib import Path
from PIL import Image
from tqdm.auto import tqdm


class VideoIndexer:

    def __init__(
        self,
        encoder,
        sampling_fps=2.0,
        batch_size=32
    ):
        if sampling_fps <= 0:
            raise ValueError("sampling_fps must be positive")

        self.encoder = encoder
        self.sampling_interval = 1.0 / sampling_fps
        self.batch_size = batch_size

    def extract_frames(self, video_path):

        video_path = Path(video_path)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0 or total_frames <= 0:
            cap.release()
            raise RuntimeError(
                f"Invalid video metadata: {video_path}"
            )

        duration = total_frames / fps

        metadata = []
        frame_batch = []
        embedding_batches = []

        video_id = video_path.stem

        timestamps = np.arange(
            0.0,
            duration,
            self.sampling_interval
        )

        try:
            for timestamp in timestamps:

                frame_index = min(
                    int(round(timestamp * fps)),
                    total_frames - 1
                )

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    frame_index
                )

                success, frame = cap.read()

                if not success:
                    continue

                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = Image.fromarray(frame)

                frame_batch.append(image)

                metadata.append({
                    "video_id": video_id,
                    "time_s": round(
                        frame_index / fps, 6
                    ),
                    "frame_index": frame_index
                })

                if len(frame_batch) >= self.batch_size:

                    embeddings = self.encoder.encode_images(
                        frame_batch
                    )

                    embedding_batches.append(
                        embeddings.numpy()
                    )

                    frame_batch.clear()

        finally:
            cap.release()

        if frame_batch:

            embeddings = self.encoder.encode_images(
                frame_batch
            )

            embedding_batches.append(
                embeddings.numpy()
            )

        if not embedding_batches:
            raise RuntimeError(
                f"No frames extracted from {video_path}"
            )

        all_embeddings = np.concatenate(
            embedding_batches,
            axis=0
        ).astype(np.float32)

        if len(metadata) != len(all_embeddings):
            raise RuntimeError(
                "Metadata and embedding count mismatch"
            )

        return all_embeddings, metadata
