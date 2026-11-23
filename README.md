# EigenFaces: Face Recognition using Principal Component Analysis

An implementation of the EigenFaces face recognition algorithm, developed for the *Mathematics for Machine Learning* (M4ML) course. The method applies **Principal Component Analysis (PCA)** to reduce the dimensionality of face images and extract their most discriminative features, modelling a low-dimensional **face space** in which recognition is performed.

## Overview

The project models the subspace of face images and uses it to solve the **face identification** problem: given an unseen image, determine which person in the training set it belongs to.

### Dataset

| Property | Value |
| --- | --- |
| Source | ORL Face Database |
| Image size | 112 × 92 pixels, grayscale |
| Subjects (classes) | 40 |
| Images per subject | 10 |
| Total images | 400 |

## Methodology

### 1. Data Preprocessing and Storage

- The original PGM images are converted to PNG using OpenCV.
- The database is stored as NumPy arrays in three shapes:
  - **4D volume:** $112 \times 92 \times 10 \times 40$ (height × width × images per class × classes)
  - **3D volume:** $10304 \times 10 \times 40$ (image vector × images per class × classes)
  - **2D matrix:** $10304 \times 400$ (image vector × total images)

### 2. Train/Test Split

- The dataset is divided into training and test sets using the parameter $t$, which sets the fraction of images per subject used for training.
- For example, $t = 0.7$ yields 7 training images and 3 test images per subject.

### 3. Mean Centering

- The **mean face** $\vec{m}$ is computed from the training set.
- The mean face is subtracted from every image column vector $\vec{f}$ in both the training and test sets, giving the centered vector $\vec{f}_{m}$.

### 4. Computing the EigenFaces

- The EigenFaces are the eigenvectors of the covariance matrix of the centered face images.
- They are obtained by applying **Singular Value Decomposition (SVD)** to the centered training matrix $\mathbf{A}$ ($D \times N$).
- The $p$ eigenvectors associated with the largest singular values are retained as the EigenFaces.

### 5. Projection and Recognition

- The top $p$ EigenFaces form the projection matrix $\mathbf{W}^T$.
- Centered training and test data are projected into the $p$-dimensional face space.
- **Identification:** each test face is assigned the identity of the nearest training face in the projected space.
- **Distance metrics:** the distance matrix is computed using both **Euclidean distance** and **cosine similarity**.
- **Evaluation:** the **recognition rate** is the number of correctly identified test faces divided by the total number of test faces.

### 6. Face Reconstruction

- Faces are reconstructed from their projections $\mathbf{F}_{transformed}$ as $\hat{F}_{init} = F_{mean} + W F_{transformed}$.
- The **total reconstruction error** over all test faces is measured with the squared Frobenius norm.

## Technologies

- **Python**
- **NumPy** — linear algebra operations (SVD, array manipulation)
- **OpenCV** (`cv2`) — image input/output and format conversion
- **Matplotlib** — visualization of the mean face, EigenFaces and distance heatmaps

## Author

Konstantinos Kotsaras, 2025
