import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

data = []
labels = []

for gender in ["Male", "Female"]:

    path = os.path.join(
        "dataset",
        gender
    )

    if not os.path.exists(path):
        print(f"Folder not found: {path}")
        continue

    label = 1 if gender == "Male" else 0

    # If you stored images inside person-name folders
    for person in os.listdir(path):

        person_path = os.path.join(path, person)

        if not os.path.isdir(person_path):
            continue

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
                (100, 100)
            )

            img = img / 255.0

            data.append(img)
            labels.append(label)

X = np.array(data)

if len(X) == 0:
    print("No images found in dataset.")
    exit()

X = X.reshape(
    -1,
    100,
    100,
    1
)

y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

os.makedirs("models", exist_ok=True)

np.save("models/X_train.npy", X_train)
np.save("models/X_test.npy", X_test)

np.save("models/y_train.npy", y_train)
np.save("models/y_test.npy", y_test)

print("Preprocessing Completed Successfully")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))