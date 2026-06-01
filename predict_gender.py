import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load trained CNN model
model = load_model("models/gender_cnn_model.h5")

# Load OpenCV face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    print("Error: Face detector not loaded")
    exit()

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Camera not found")
    exit()

print("Gender Recognition Started...")
print("Press ESC to Exit")

while True:

    ret, frame = camera.read()

    if not ret:
        print("Failed to capture frame")
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(50, 50)
    )

    for (x, y, w, h) in faces:

        # Extract face
        face = gray[y:y+h, x:x+w]

        # Resize to model input size
        face = cv2.resize(
            face,
            (100, 100)
        )

        # Normalize
        face = face.astype("float32") / 255.0

        # Reshape for CNN
        face = np.reshape(
            face,
            (1, 100, 100, 1)
        )

        # Predict
        prediction = model.predict(
            face,
            verbose=0
        )[0][0]

        if prediction > 0.5:
            gender = "Male"
            confidence = prediction * 100
        else:
            gender = "Female"
            confidence = (1 - prediction) * 100

        # Draw rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Display result
        cv2.putText(
            frame,
            f"{gender} ({confidence:.1f}%)",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "Gender Recognition",
        frame
    )

    # Press ESC key to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

camera.release()
cv2.destroyAllWindows()