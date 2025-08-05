# 👤 Face Recognition using KNN and OpenCV

This project implements a simple real-time face recognition system using OpenCV and a custom K-Nearest Neighbors (KNN) classifier. It uses Haar Cascade for face detection and classifies faces based on collected samples saved as `.npy` files.

---

## 📌 Features

- Real-time webcam face detection using Haar Cascades  
- Face recognition using a custom KNN implementation  
- Simple `.npy` based dataset structure per person  
- Works without training a model (lazy learner approach)

---

## 🛠️ Technologies Used

- Python 3
- OpenCV
- NumPy

---

## 📸 How It Works
 1. **Test camera (`videoread.py`)**
   - Runs a simple script to open your webcam and verify it's working properly.
   - Press `q` to exit the video window.

2. **Data Collection (`facedata.py`)**
   - Captures your face from webcam
   - Crops and resizes faces to 100x100
   - Saves multiple samples in one `.npy` file
  Before running this script, **create a folder named `face_dataset`** in the project directory. All collected face data will be saved there.

3. **Face Recognition (`facerecognition.py`)**
   - Loads all `.npy` files from `face_dataset/`
   - Uses Haar cascade to detect faces
   - Uses custom KNN to compare new face to stored ones
   - Recognizes and labels known faces in real-time

---
## 🔢 How KNN Works in This Project

### 📌 What is KNN?

**K-Nearest Neighbors (KNN)** is a simple, non-parametric, and instance-based machine learning algorithm used for **classification** and **regression**. It works on the principle of similarity:  
> *"Things that are similar are likely to belong to the same class."*

---

### 🧠 Why KNN for Face Recognition?

In this project, we use KNN because:

- It requires **no training time** — the model simply stores the dataset.
- It’s effective for small-scale image recognition tasks.
- It's easy to implement and customize.

---

### ⚙️ How KNN is Used Here

1. **Face samples** are collected and stored in `.npy` files per person in face_dataset folder.
2. Each face image is resized (100x100) and **flattened** into a 1D vector of pixel values.
3. When a new face is detected from the webcam:
   - It is cropped, resized, and flattened.
   - KNN compares this new face with all stored vectors.
4. **Euclidean distance** is used to measure similarity between faces.
5. The algorithm picks the **k closest matches** (neighbors).
6. The most common label among those neighbors is chosen as the **predicted identity**.

---

### 🧮 Example (Simplified):

Assume `k = 5`. If the 5 nearest known faces have labels:
Then:
- Label `0` appears 3 times
- Label `1` appears 2 times  
✅ So the predicted label is `0`.

---

### 🧪 Custom KNN in This Project

The `knn()` function you wrote manually:
- Accepts the entire dataset + the new face vector
- Loops over all samples and calculates Euclidean distance
- Sorts them by distance
- Picks the top `k`
- Returns the label with the highest frequency

This approach is simple but effective for small datasets.
---


## ✨ Author

Made with ❤️ by **Tharundi Lavanya**  
🎓 BSc (Hons) in Artificial Intelligence – University of Moratuwa  
🔗 [GitHub Profile](https://github.com/tharundilavanya)


