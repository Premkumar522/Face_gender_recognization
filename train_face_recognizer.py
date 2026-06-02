import os
import cv2
import numpy as np
import pickle

dataset_path = "dataset"

faces = []
labels = []
label_ids = {}

current_id = 0

for gender in os.listdir(dataset_path):

    gender_path = os.path.join(dataset_path, gender)

    if not os.path.isdir(gender_path):
        continue

    for person in os.listdir(gender_path):

        person_path = os.path.join(
            gender_path,
            person
        )

        if not os.path.isdir(person_path):
            continue

        if person not in label_ids:
            label_ids[person] = current_id
            current_id += 1

        label = label_ids[person]

        for image in os.listdir(person_path):

            img_path = os.path.join(
                person_path,
                image
            )

            img = cv2.imread(
                img_path,
                cv2.IMREAD_GRAYSCALE
            )

            if img is None:
                continue

            img = cv2.resize(
                img,
                (100,100)
            )

            faces.append(img)
            labels.append(label)

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.train(
    faces,
    np.array(labels)
)

os.makedirs("models", exist_ok=True)

recognizer.save(
    "models/face_model.yml"
)

with open(
    "models/labels.pkl",
    "wb"
) as f:
    pickle.dump(
        label_ids,
        f
    )

print("Face Recognition Model Saved")