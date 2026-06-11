   # Face Gender Recognition using Deep Learning and OpenCV

## Project Overview

The Face Gender Recognition System is a Computer Vision and Deep Learning application that automatically detects human faces through a webcam and predicts the gender of the detected person in real time.

The system uses OpenCV for face detection and a Convolutional Neural Network (CNN) model for gender classification. Images are collected through a webcam, preprocessed, trained using a CNN architecture, and then used for real-time prediction.

---

## Project Objectives

* Detect human faces using a webcam.
* Build a custom dataset by capturing facial images.
* Train a Deep Learning model to classify gender.
* Perform real-time gender prediction.
* Understand Computer Vision and Deep Learning concepts.

---

## Technologies Used

### Programming Language

* Python

### Computer Vision

* OpenCV

### Deep Learning

* TensorFlow
* Keras

### Data Processing

* NumPy

### Machine Learning Utilities

* Scikit-Learn

---

## Libraries Used

```python
opencv-python
tensorflow
keras
numpy
scikit-learn
```

### Purpose of Each Library

#### OpenCV

Used for:

* Webcam access
* Face detection
* Image preprocessing
* Drawing bounding boxes around faces

#### TensorFlow

Used for:

* Building Deep Learning models
* Training CNN architecture
* Model optimization

#### Keras

Used for:

* Creating CNN layers
* Model training and evaluation
* Saving and loading trained models

#### NumPy

Used for:

* Numerical computations
* Image array manipulation
* Data normalization

#### Scikit-Learn

Used for:

* Train-test splitting
* Dataset preparation
* Model evaluation support

---

## Project Workflow

### Step 1: Image Collection

The system captures facial images using a webcam.

Input:

* Person Name
* Gender

Output:

* 50 facial images stored in dataset folders.

Example:

dataset/
├── Male/
│   └── PremKumar/
├── Female/
│   └── Sita/

---

### Step 2: Data Preprocessing

The captured images are:

* Converted to grayscale
* Resized to 100x100 pixels
* Normalized between 0 and 1
* Converted into NumPy arrays

This improves training efficiency and model performance.

---

### Step 3: CNN Model Training

A Convolutional Neural Network (CNN) is trained using the preprocessed dataset.

CNN Architecture:

1. Conv2D Layer
2. MaxPooling Layer
3. Conv2D Layer
4. MaxPooling Layer
5. Conv2D Layer
6. MaxPooling Layer
7. Flatten Layer
8. Dense Layer
9. Dropout Layer
10. Output Layer (Sigmoid)

---

## Why CNN?

CNNs are highly effective for image classification because they:

* Automatically extract facial features
* Detect patterns and textures
* Reduce manual feature engineering
* Provide better image recognition accuracy

---

## Activation Functions Used

### ReLU

Used in hidden layers because:

* Faster training
* Solves vanishing gradient problems

### Sigmoid

Used in output layer because:

* Binary classification problem
* Outputs probability between 0 and 1

---

## Optimizer Used

### Adam Optimizer

Advantages:

* Faster convergence
* Adaptive learning rate
* Better performance on image datasets

---

## Loss Function

### Binary Cross Entropy

Used because:

* Gender classification has two classes

  * Male
  * Female

---

## Real-Time Prediction

The trained CNN model is loaded and connected to the webcam.

Process:

Face Detection → Image Preprocessing → CNN Prediction → Gender Display

Output Example:

Male (95.2%)

Female (92.8%)

---

## Features

* Real-time Face Detection
* Real-time Gender Prediction
* Webcam Integration
* Deep Learning Based Classification
* Custom Dataset Creation
* CNN Model Training
* Easy Deployment

---

## Applications

* Smart Surveillance Systems
* Human Computer Interaction
* Retail Customer Analytics
* Access Control Systems
* AI-based Security Solutions

---

## Future Enhancements

* Face Recognition with Person Name
* Age Prediction
* Emotion Detection
* Attendance Management System
* Multi-Person Detection

---

## Conclusion

This project demonstrates the practical implementation of Computer Vision and Deep Learning by combining OpenCV and CNN architectures to perform real-time gender recognition. It provides hands-on experience in dataset creation, image preprocessing, neural network training, and real-world AI application development.
