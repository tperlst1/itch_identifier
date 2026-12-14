
import cv2
import numpy as np

# Image coordinates of visible ground reference points.
# Replace these example coordinates with coordinates
# measured from your actual camera image.

image_points = np.array([
    [33, 461],
    [590, 470],
    [85, 230],
    [560, 233],
    [121, 54],
    [544, 53]
], dtype=np.float32)

# Corresponding measured ground coordinates in meters.
# Origin (0, 0) represents the user's ground position.

ground_points = np.array([
    [-0.50, 0.50],
    [ 0.50, 0.50],
    [-0.50, 1.00],
    [ 0.50, 1.00],
    [-0.50, 1.50],
    [ 0.50, 1.50]
], dtype=np.float32)

# Calculate image-to-ground transformation.
homography, mask = cv2.findHomography(
    image_points,
    ground_points,
    cv2.RANSAC
)

if homography is None:
    raise RuntimeError("Camera calibration failed.")

# Save calibration.
np.savez(
    "/home/jetson_labs/itch_identifier/models/ground_calibration.npz",
    homography=homography
)

print("Ground-plane calibration saved.")
