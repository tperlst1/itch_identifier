import cv2
import os

os.makedirs("calibration", exist_ok=True)

# Open camera (0 = default webcam)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access camera")

print("Press SPACE to capture calibration image.")
print("Press ESC to exit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    cv2.imshow("Ground Calibration", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 32:  # SPACE
        cv2.imwrite("calibration_photo.jpg", frame)
        print("Calibration photo saved!")
        break

    elif key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()