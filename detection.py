
from ultralytics import YOLO
import cv2
import numpy as np

# Load YOLO model
model = YOLO("yolo11n.pt")


# Function to detect blue colour
def is_blue_car(car_image):
    hsv = cv2.cvtColor(car_image, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([90, 50, 50])
    upper_blue = np.array([130, 255, 255])

    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    blue_pixels = cv2.countNonZero(mask)
    total_pixels = car_image.shape[0] * car_image.shape[1]

    blue_ratio = blue_pixels / total_pixels

    return blue_ratio > 0.20


# Read input image
image = cv2.imread("uploads/traffic.jpeg")

if image is None:
    print("Image not found! Check the file path.")
    exit()

print("Image loaded successfully!")

# Detect objects
results = model(image)

print("Detection completed!")

# Initialize counters
car_count = 0
person_count = 0
blue_car_count = 0

# Process detections
for result in results:
    for box in result.boxes:

        class_id = int(box.cls[0])

        # Get bounding box coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Car detection
        if class_id == 2:
            car_count += 1

            # Extract car region
            car_image = image[y1:y2, x1:x2]

            # Check car colour
            if car_image.size > 0 and is_blue_car(car_image):
                box_color = (0, 0, 255)
                label = "Blue Car"
                blue_car_count += 1

            else:
                box_color = (255, 0, 0)
                label = "Other Car"

            # Draw rectangle
            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                box_color, 2
            )

            # Display label
            cv2.putText(
                image, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                box_color, 2
            )

        # Person detection
        elif class_id == 0:
            person_count += 1

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                image, "Person", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2
            )

# Display counts
print("Total Cars:", car_count)
print("Total People:", person_count)
print("Total Blue Cars:", blue_car_count)

# Save processed image
cv2.imwrite("uploads/detected_traffic.jpeg", image)

print("Detected image saved successfully!")

# Display processed image
cv2.imshow("Car Colour and Person Detection", image)

cv2.waitKey(0)
cv2.destroyAllWindows()
