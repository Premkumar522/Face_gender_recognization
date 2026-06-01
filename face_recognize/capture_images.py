import cv2
import os

name = input("Enter Person Name: ").strip()
gender = input("Enter Gender (Male/Female): ").strip()

base_folder = "dataset"

gender_folder = os.path.join(
    base_folder,
    gender
)

person_folder = os.path.join(
    gender_folder,
    name
)

os.makedirs(
    person_folder,
    exist_ok=True
)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    print("Face detector not loaded")
    exit()

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not found")
    exit()

count = 0

print("Camera Opened")
print("Capturing Images")

while True:

    ret, frame = camera.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        1.3,
        5
    )

    for (x, y, w, h) in faces:

        face = gray[
            y:y+h,
            x:x+w
        ]

        face = cv2.resize(
            face,
            (100,100)
        )

        count += 1

        image_path = os.path.join(
            person_folder,
            f"{name}_{count}.jpg"
        )

        cv2.imwrite(
            image_path,
            face
        )

        cv2.rectangle(
            frame,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            f"{count}/50",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

    cv2.imshow(
        "Capture Dataset",
        frame
    )

    if count >= 50:
        print("50 Images Saved")
        break

    if cv2.waitKey(1) & 0xFF == 27:
        break

camera.release()
cv2.destroyAllWindows()