# Image Classification using Convolutional Neural Networks (CNN)

## Overview

This project implements an Image Classification model using Convolutional Neural Networks (CNN) with TensorFlow and Keras. The model is trained on a custom image dataset and learns to classify images into different categories.

The project covers:

* Data preprocessing
* Image validation and cleaning
* Dataset creation using TensorFlow
* CNN model building
* Model training and evaluation
* Prediction on new images
* Model saving for deployment

---

## Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* OpenCV
* Matplotlib
* Jupyter Notebook

---

## Project Structure

```text
Image_Classification/
│
├── data/
│   ├── class_1/
│   ├── class_2/
│   └── ...
│
├── logs/
├── models/
│   └── image_classifier_models.h5
│
└── image_classification.ipynb
```

---

## Features

### Data Cleaning

The project automatically checks image files and removes unsupported or corrupted images.

Supported formats:

* JPEG
* JPG
* PNG
* BMP

---

### Dataset Loading

Images are loaded using TensorFlow's directory-based dataset loader.

```python
data = tf.keras.utils.image_dataset_from_directory('data')
```

---

### Data Preprocessing

* Image resizing to 256 × 256
* Data normalization
* Train, Validation, and Test splitting

---

## CNN Architecture

The model consists of:

1. Convolution Layer (16 Filters)
2. Max Pooling Layer
3. Convolution Layer (32 Filters)
4. Max Pooling Layer
5. Convolution Layer (16 Filters)
6. Max Pooling Layer
7. Flatten Layer
8. Dense Layer (256 Neurons)
9. Output Layer (Sigmoid Activation)

```python
model.add(Conv2D(16,(3,3),activation='relu'))
model.add(MaxPooling2D())

model.add(Conv2D(32,(3,3),activation='relu'))
model.add(MaxPooling2D())

model.add(Conv2D(16,(3,3),activation='relu'))
model.add(MaxPooling2D())

model.add(Flatten())
model.add(Dense(256,activation='relu'))
model.add(Dense(1,activation='sigmoid'))
```

---

## Model Compilation

```python
model.compile(
    optimizer='adam',
    loss='BinaryCrossentropy',
    metrics=['accuracy']
)
```

---

## Training

The model is trained for 25 epochs with TensorBoard support.

```python
hist = model.fit(
    train,
    epochs=25,
    validation_data=val
)
```

---

## Evaluation Metrics

The model is evaluated using:

* Accuracy
* Precision
* Recall

```python
from tensorflow.keras.metrics import Precision, Recall, BinaryAccuracy
```

---

## Prediction

Prediction on a custom image:

```python
yhat = model.predict(
    np.expand_dims(resize/255, 0)
)
```

The output determines the predicted image class.

---

## Model Saving

The trained model is saved for future use.

```python
model.save('image_classifier_models.h5')
```

---

## Results

The CNN successfully learns image features and performs image classification with good accuracy on unseen test images.

Performance is evaluated using:

* Training Accuracy
* Validation Accuracy
* Precision
* Recall

---

## Future Improvements

* Data Augmentation
* Transfer Learning (VGG16, ResNet50, MobileNet)
* Hyperparameter Tuning
* Multi-Class Classification
* Web Application Deployment
* Real-Time Camera Prediction

---

## Author

**Radhil V**

B.Tech Information Technology
Cochin University of Science and Technology (CUSAT)

---
