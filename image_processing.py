import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans


def load_image_from_upload(uploaded_file):
    """
    Read a Streamlit uploaded image file and return it as a NumPy RGB array.
    """
    try:
        pil_image = Image.open(uploaded_file).convert("RGB")
        return np.array(pil_image)
    except Exception as e:
        raise ValueError(f"Could not read the uploaded image: {e}")


def resize_image(image_rgb, max_dim=300):
    """
    Resize the image while keeping its aspect ratio so K-Means runs quickly.
    """
    height, width = image_rgb.shape[:2]
    if max(height, width) <= max_dim:
        return image_rgb

    scale = max_dim / float(max(height, width))
    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(image_rgb, new_size, interpolation=cv2.INTER_AREA)


def extract_image_palette(image_rgb, num_colors=5):
    """
    Extract dominant colors and their percentages from an RGB image using K-Means.

    Returns:
        colors (list of tuples): Dominant RGB colors sorted by percentage (descending).
        percentages (list of floats): Percentage of pixels belonging to each color.
    """
    if image_rgb is None or image_rgb.size == 0:
        raise ValueError("Input image is empty.")

    if not (1 <= num_colors <= 12):
        raise ValueError("num_colors must be between 1 and 12.")

    # 1. Resize for faster clustering
    resized = resize_image(image_rgb, max_dim=300)

    # 2. Reshape from (H, W, 3) into a 2D array of pixels: (num_pixels, 3)
    pixels = resized.reshape(-1, 3)

    # Handle images with fewer unique colors than requested clusters
    unique_colors = np.unique(pixels, axis=0)
    actual_k = min(num_colors, len(unique_colors))

    # 3. Apply K-Means clustering
    kmeans = KMeans(n_clusters=actual_k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(pixels)

    # 4. Cluster centers are the dominant RGB colors
    centers = kmeans.cluster_centers_

    # 5. Count pixels in each cluster to calculate percentages
    counts = np.bincount(labels)
    total_pixels = len(labels)
    percentages = (counts / total_pixels) * 100.0

    # 6. Sort colors from highest percentage to lowest
    sorted_indices = np.argsort(-percentages)
    sorted_colors = [tuple(int(round(c)) for c in centers[i]) for i in sorted_indices]
    sorted_percentages = [float(percentages[i]) for i in sorted_indices]

    return sorted_colors, sorted_percentages