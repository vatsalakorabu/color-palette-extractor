import os
import tempfile
import cv2
import numpy as np
from sklearn.cluster import KMeans

from image_processing import extract_image_palette, resize_image


def save_uploaded_video_temp(uploaded_file):
    """
    Save a Streamlit uploaded video to a temporary file so OpenCV can read it.
    Returns the temporary file path.
    """
    suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_file.write(uploaded_file.read())
    temp_file.close()
    return temp_file.name


def extract_video_palette(
    video_path,
    num_colors=5,
    interval_seconds=2.0,
    max_frames=30,
    progress_callback=None,
):
    """
    Sample frames from a video at regular intervals and extract:
      - Overall dominant color palette for the entire video
      - Frame-wise palettes with timestamps

    Returns a dictionary containing:
      - overall_colors: list of RGB tuples
      - overall_percentages: list of floats
      - frame_results: list of dicts (timestamp, frame_rgb, colors, percentages)
      - duration: total video duration in seconds
      - fps: frames per second
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video file.")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0.0

        frame_step = max(1, int(round(fps * interval_seconds)))

        # Calculate which frame indices to sample
        sample_indices = list(range(0, total_frames, frame_step))
        if len(sample_indices) > max_frames:
            # Evenly space out frames if the video is long
            sample_indices = np.linspace(0, total_frames - 1, max_frames, dtype=int).tolist()

        frame_results = []
        combined_pixels = []

        for idx, frame_num in enumerate(sample_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                continue

            # OpenCV reads BGR; convert to RGB
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            timestamp = frame_num / fps

            # Extract dominant colors for this individual frame
            colors, percentages = extract_image_palette(frame_rgb, num_colors=num_colors)

            # Store a small thumbnail for display in the UI
            thumb = resize_image(frame_rgb, max_dim=240)
            frame_results.append(
                {
                    "timestamp": timestamp,
                    "frame_rgb": thumb,
                    "colors": colors,
                    "percentages": percentages,
                }
            )

            # Collect downscaled pixels for the overall video palette
            small_frame = resize_image(frame_rgb, max_dim=100)
            combined_pixels.append(small_frame.reshape(-1, 3))

            if progress_callback:
                progress_callback((idx + 1) / len(sample_indices))

        if not frame_results:
            raise ValueError("No readable frames were found in the video.")

        # Combine pixels from all sampled frames for the overall video palette
        all_pixels = np.vstack(combined_pixels)
        unique_colors = np.unique(all_pixels, axis=0)
        actual_k = min(num_colors, len(unique_colors))

        kmeans = KMeans(n_clusters=actual_k, n_init=10, random_state=42)
        labels = kmeans.fit_predict(all_pixels)
        centers = kmeans.cluster_centers_

        counts = np.bincount(labels)
        percentages = (counts / len(labels)) * 100.0

        sorted_indices = np.argsort(-percentages)
        overall_colors = [
            tuple(int(round(c)) for c in centers[i]) for i in sorted_indices
        ]
        overall_percentages = [float(percentages[i]) for i in sorted_indices]

        return {
            "overall_colors": overall_colors,
            "overall_percentages": overall_percentages,
            "frame_results": frame_results,
            "duration": duration,
            "fps": fps,
        }
    finally:
        cap.release()


def create_color_timeline(frame_results, width=900, height=120):
    """
    Build a horizontal timeline image where each vertical slice shows
    the most dominant color of each sampled frame in chronological order.
    """
    num_frames = len(frame_results)
    if num_frames == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)

    timeline = np.zeros((height, width, 3), dtype=np.uint8)
    slice_width = width / num_frames

    for i, item in enumerate(frame_results):
        start_x = int(round(i * slice_width))
        end_x = int(round((i + 1) * slice_width))
        dominant_color = item["colors"][0]  # Top dominant color of the frame
        timeline[:, start_x:min(end_x, width)] = dominant_color

    return timeline