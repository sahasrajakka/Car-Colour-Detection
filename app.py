
import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

# ------------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="Car Colour Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Car Colour Detection System")

st.write(
    "Upload a traffic image to detect cars, "
    "identify blue cars, and count people."
)

# ------------------------------------------------
# 2. LOAD YOLO MODEL
# ------------------------------------------------

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

model = load_model()

# ------------------------------------------------
# 3. BLUE COLOUR DETECTION FUNCTION
# ------------------------------------------------

def is_blue_car(car_image):
    hsv = cv2.cvtColor(car_image, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([90, 50, 50])
    upper_blue = np.array([130, 255, 255])

    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    blue_pixels = cv2.countNonZero(mask)

    total_pixels = (
        car_image.shape[0] * car_image.shape[1]
    )

    blue_ratio = blue_pixels / total_pixels

    return blue_ratio > 0.20

# ------------------------------------------------
# 4. OBJECT DETECTION FUNCTION
# ------------------------------------------------

def detect_objects(image):

    car_count = 0
    person_count = 0
    blue_car_count = 0

    results = model(image)

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])

            x1, y1, x2, y2 = map(
                int, box.xyxy[0]
            )

            # CAR DETECTION
            if class_id == 2:

                car_count += 1

                car_image = image[y1:y2, x1:x2]

                if car_image.size > 0 and is_blue_car(car_image):

                    color = (0, 0, 255)
                    label = "Blue Car"

                    blue_car_count += 1

                else:

                    color = (255, 0, 0)
                    label = "Other Car"

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    image,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

            # PERSON DETECTION
            elif class_id == 0:

                person_count += 1

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    image,
                    "Person",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    return (
        image,
        car_count,
        person_count,
        blue_car_count
    )

# ------------------------------------------------
# 5. IMAGE UPLOADER
# ------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a traffic image",
    type=["jpg", "jpeg", "png"],
    key="traffic_image_uploader"
)

# ------------------------------------------------
# 6. IMAGE PREVIEW
# ------------------------------------------------

if uploaded_file is not None:

    pil_image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Original Image Preview")

    st.image(
        pil_image,
        caption="Uploaded Traffic Image"
    )

    # ------------------------------------------------
    # 7. DETECTION BUTTON
    # ------------------------------------------------

    if st.button(
        "Detect Cars and People",
        key="detect_button"
    ):

        image = cv2.cvtColor(
            np.array(pil_image),
            cv2.COLOR_RGB2BGR
        )

        with st.spinner("Detecting cars and people..."):

            processed_image, cars, people, blue_cars = (
                detect_objects(image)
            )

        # ------------------------------------------------
        # 8. DISPLAY COUNTS
        # ------------------------------------------------

        st.subheader("Detection Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Cars", cars)
        col2.metric("Blue Cars", blue_cars)
        col3.metric("Total People", people)

        # ------------------------------------------------
        # 9. DISPLAY PROCESSED IMAGE
        # ------------------------------------------------

        st.subheader("Processed Image")

        processed_rgb = cv2.cvtColor(
            processed_image,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            processed_rgb,
            caption="Car and Person Detection Output"
        )
