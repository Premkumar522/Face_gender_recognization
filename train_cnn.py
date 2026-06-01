import os
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout

required_files = [
    "models/X_train.npy",
    "models/X_test.npy",
    "models/y_train.npy",
    "models/y_test.npy"
]

for file in required_files:
    if not os.path.exists(file):
        print(f"Missing File: {file}")
        print("Run preprocess_data.py first")
        exit()

X_train = np.load("models/X_train.npy")
X_test = np.load("models/X_test.npy")

y_train = np.load("models/y_train.npy")
y_test = np.load("models/y_test.npy")

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

model = Sequential()

model.add(
    Conv2D(
        32,
        (3,3),
        activation="relu",
        input_shape=(100,100,1)
    )
)

model.add(
    MaxPooling2D((2,2))
)

model.add(
    Conv2D(
        64,
        (3,3),
        activation="relu"
    )
)

model.add(
    MaxPooling2D((2,2))
)

model.add(
    Conv2D(
        128,
        (3,3),
        activation="relu"
    )
)

model.add(
    MaxPooling2D((2,2))
)

model.add(Flatten())

model.add(
    Dense(
        128,
        activation="relu"
    )
)

model.add(
    Dropout(0.5)
)

model.add(
    Dense(
        1,
        activation="sigmoid"
    )
)

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=16
)

loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print(f"Accuracy: {accuracy*100:.2f}%")

model.save(
    "models/gender_cnn_model.h5"
)

print("Model Saved Successfully")