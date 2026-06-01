import cv2
import os

# User Inputs
name = input("Enter Person Name: ").strip()
gender = input("Enter Gender (Male/Female): ").strip()

# Create folder
folder = os.path.join("dataset", gender, name)
os.makedirs(folder, exist_ok=True)

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    print("Error: Face detector not loaded")
    exit()

# Open camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Camera not found")
    exit()

count = 0

print("\nCamera Opened Successfully")
print("Look at the camera")
print("Capturing 50 images...\n")

while True:

    ret, frame = camera.read()

    if not ret:
        print("Failed to read camera")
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

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(
            face,
            (100, 100)
        )

        count += 1

        image_path = os.path.join(
            folder,
            f"{name}_{count}.jpg"
        )

        cv2.imwrite(
            image_path,
            face
        )

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Captured: {count}/50",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "Dataset Collection",
        frame
    )

    if count >= 50:
        print("\n50 Images Captured Successfully")
        break

    if cv2.waitKey(1) & 0xFF == 27:
        print("\nCapture Stopped")
        break

camera.release()
cv2.destroyAllWindows()

print("\nImages saved in:")
print(folder)