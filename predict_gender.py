import cv2
import numpy as np
import pickle

from tensorflow.keras.models import load_model

# Gender Model
gender_model = load_model(
    "models/gender_cnn_model.h5"
)

# Face Recognition Model
recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.read(
    "models/face_model.yml"
)

# Labels
with open(
    "models/labels.pkl",
    "rb"
) as f:
    labels = pickle.load(f)

names = {
    value:key
    for key,value
    in labels.items()
}

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)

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

    for (x,y,w,h) in faces:

        face = gray[
            y:y+h,
            x:x+w
        ]

        face = cv2.resize(
            face,
            (100,100)
        )

        # Person Recognition
        id_, confidence = recognizer.predict(
            face
        )

        if confidence < 80:
            person_name = names.get(
                id_,
                "Unknown"
            )
        else:
            person_name = "Unknown"

        # Gender Prediction
        cnn_face = face / 255.0

        cnn_face = cnn_face.reshape(
            1,
            100,
            100,
            1
        )

        prediction = gender_model.predict(
            cnn_face,
            verbose=0
        )[0][0]

        gender = (
            "Male"
            if prediction > 0.5
            else "Female"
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
            f"{person_name} | {gender}",
            (x,y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

    cv2.imshow(
        "Person + Gender Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == 27:
        break

camera.release()
cv2.destroyAllWindows()