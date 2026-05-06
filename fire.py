from ultralytics import YOLO
import cvzone
import cv2
import math

# ----------- CONFIG ----------- #
# video_path = r'C:\Users\asds4\Desktop\Smoke Detection\New folder (2)\Model testing\fire2.mp4'
webcam_index = 0  # Use 0 for default webcam, 1 for second camera, etc.
model_path = 'fire.pt'
confidence_threshold = 50
# ------------------------------ #

# Load model
model = YOLO(model_path)

# Open webcam instead of video file
cap = cv2.VideoCapture(webcam_index)

# Set webcam properties for better performance
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)    # Disable autofocus if supported

if not cap.isOpened():
    print("❌ Error: Could not open webcam.")
    print("Try changing webcam_index to 1 or check Device Manager.")
    exit()

classnames = ['fire']

while True:
    ret, frame = cap.read()

    # Stop if frame fails to read
    if not ret or frame is None:
        print("❌ Error: Failed to read frame from webcam.")
        break

    # Resize frame safely
    frame = cv2.resize(frame, (640, 480))

    # Run YOLO inference
    results = model(frame, stream=True)

    for info in results:
        if info.boxes is None:
            continue

        for box in info.boxes:
            confidence = int(math.ceil(box.conf[0] * 100))
            cls = int(box.cls[0])

            if confidence > confidence_threshold:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)

                # Label
                label = f'{classnames[cls]} {confidence}%'

                cvzone.putTextRect(
                    frame,
                    label,
                    [x1 + 8, y1 + 30],
                    scale=1.2,
                    thickness=2
                )

    # Display frame
    cv2.imshow("Fire Detection - Webcam", frame)

    # Exit on ESC
    if cv2.waitKey(1) & 0xFF == 27:
        print("🛑 Stopped by user (ESC pressed).")
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()