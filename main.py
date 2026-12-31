
import cv2
from ultralytics import YOLO

# Load the pretrained YOLO model
model = YOLO("yolo11n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Unable to access webcam")
        break

    # Detect objects
    results = model(frame)

    # Draw bounding boxes and labels
    output = results[0].plot()

    # Display video
    cv2.imshow("CodeAlpha Object Detection", output)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
