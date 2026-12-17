<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" alt="EigenFaces: face recognition with Principal Component Analysis" width="100%">
</picture>

<br><br>

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)

**[Highlights](#highlights)** · **[How it works](#how-it-works)** · **[Results](#results)** · **[Run it](#run-it)** · **[Dataset](#dataset-and-credits)**

</div>

<br>

An implementation of **EigenFaces**, the classic face recognition method of Turk and Pentland, built for the _Mathematics for Machine Learning_ course at Harokopio University. **Principal Component Analysis** turns every 112 × 92 face photo into a handful of numbers, and a new face is recognised by finding the closest face in that small space.

The PCA is written by hand with NumPy: mean centering, Singular Value Decomposition, projection and reconstruction.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.png">
  <img src="assets/pipeline-light.png" alt="The pipeline: 280 training faces, the mean face, the first four eigenfaces, a new face described by 30 weights, and the nearest training face, which is the same person" width="100%">
</picture>

## Highlights

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>95.8% recognised</h3>
      Faces the model has never seen are matched to the right person, out of 40 people, with 7 training photos each.
    </td>
    <td width="33%" valign="top">
      <h3>30 numbers per face</h3>
      Each face is compared through 30 weights instead of 10,304 pixels: over 300 times less data.
    </td>
    <td width="33%" valign="top">
      <h3>PCA from scratch</h3>
      The face space comes from an SVD of the centred training matrix, not from a ready-made PCA class.
    </td>
  </tr>
</table>

### Faces rebuilt from eigenfaces

Every face is the mean face plus a weighted sum of eigenfaces. The more eigenfaces you keep, the more detail comes back:

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/reconstruction-dark.webp">
  <img src="assets/reconstruction-light.webp" alt="Animation: four faces rebuilt from 1 up to 280 eigenfaces, becoming sharper as more are used" width="640">
</picture>
</p>

<sub>Four training faces rebuilt from p = 1 to 280 eigenfaces. Faces the model has not seen come back less sharp: see [the test faces](eigenfaces_output/6_2_Reconstructed_Faces.png).</sub>

## How it works

1. **Load.** The 400 photos are read with OpenCV and stored as a 4D array ($112 \times 92 \times 10 \times 40$), a 3D array ($10304 \times 10 \times 40$) and a 2D matrix ($10304 \times 400$), one column per face.
2. **Split.** For each person, a fraction $t$ of the photos is chosen at random for training and the rest for testing. With $t = 0.7$: 7 training and 3 test photos per person.
3. **Centre.** The mean face $\vec{m}$ of the training set is subtracted from every face, giving the centred matrix $\mathbf{A}$ ($D \times N$).
4. **Find the eigenfaces.** The SVD $\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^T$ gives the eigenvectors of the covariance matrix as the columns of $\mathbf{U}$. The $p$ columns with the largest singular values are the eigenfaces $\mathbf{W}$.
5. **Project.** Each centred face becomes $p$ weights: $\vec{y} = \mathbf{W}^T (\vec{f} - \vec{m})$.
6. **Recognise.** A test face gets the identity of the nearest training face, by **Euclidean** or **cosine** distance.
7. **Reconstruct.** A face is rebuilt as $\hat{f} = \vec{m} + \mathbf{W}\vec{y}$, and the total error is the squared Frobenius norm over all test faces.

## Results

Recognition rate on the test faces, with Euclidean distance:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/recognition-dark.png">
  <img src="assets/recognition-light.png" alt="Recognition rate against the number of eigenfaces for four train and test splits. With 7 training photos per person it reaches 95.8% at 30 eigenfaces" width="100%">
</picture>

| Training photos per person | p = 2 | p = 5 | p = 20 | p = 30 | p = 50 |
| -------------------------- | ----- | ----- | ------ | ------ | ------ |
| 2 of 10                    | 37.2% | 60.0% | 77.8%  | 78.4%  | 80.3%  |
| 5 of 10                    | 39.0% | 78.0% | 92.0%  | 92.5%  | 93.5%  |
| 7 of 10                    | 40.0% | 87.5% | 94.2%  | 95.8%  | 95.8%  |
| 9 of 10                    | 47.5% | 87.5% | 95.0%  | 95.0%  | 95.0%  |

What the numbers show:

- **A few eigenfaces carry most of the identity.** Going from 2 to 20 eigenfaces more than doubles the rate. After about 30, adding more changes little.
- **Training photos matter more than eigenfaces.** With 2 photos per person the rate stays near 80%. With 5 or more it passes 92%.
- **Euclidean and cosine agree** once there are enough eigenfaces: both reach 95.8% at p = 30 with 7 training photos. With only 2 eigenfaces, cosine drops to 12.5%, because two numbers say little about the direction of a face.
- **Reconstruction error falls steadily**, by 70% from p = 2 to p = 100 on the test faces.

<details>
<summary><b>More figures</b></summary>
<br>

| Mean face                                                   | First four eigenfaces                                                |
| ----------------------------------------------------------- | -------------------------------------------------------------------- |
| <img src="eigenfaces_output/3_1_Mean_Face.png" width="200"> | <img src="eigenfaces_output/4_1_First_4_EigenFaces.png" width="560"> |

| Faces on the first two eigenfaces                               | Distance matrices (p = 50)                                              |
| --------------------------------------------------------------- | ----------------------------------------------------------------------- |
| <img src="eigenfaces_output/5_3_2D_Projection.png" width="380"> | <img src="eigenfaces_output/5_1_Distance_Matrices_p50.png" width="380"> |

| Reconstruction error against p                                            | Test faces rebuilt                                                    |
| ------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| <img src="eigenfaces_output/6_1_Reconstruct_Error_Sweep.png" width="380"> | <img src="eigenfaces_output/6_2_Reconstructed_Faces.png" width="380"> |

</details>

## Run it

You need Python 3 with NumPy, OpenCV, Matplotlib and scikit-learn:

```bash
git clone https://github.com/kotsarakos/EigenFaces-PCA-Face-Recognition.git
cd EigenFaces-PCA-Face-Recognition
pip install numpy opencv-python matplotlib scikit-learn
python eigenfaces.py
```

The script runs every step, prints the recognition and reconstruction results, and saves the figures and arrays in `eigenfaces_output/`. The faces are already included as PNG files. To start from the original PGM files, put them in `pgm_faces/s1` … `pgm_faces/s40` and the script converts them first.

## Project structure

```text
EigenFaces-PCA-Face-Recognition/
├── eigenfaces.py            the whole pipeline, one function per step
├── eigenfaces_output/
│   ├── png_faces/s1…s40/    the 400 face photos, 10 per person
│   ├── *.png                figures: mean face, eigenfaces, distances, results
│   └── *.npy                saved arrays: database, split, eigenvectors, distances
└── assets/                  images for this README
```

## Tech stack

| Area               | Technologies                                           |
| ------------------ | ------------------------------------------------------ |
| **Linear algebra** | NumPy: SVD, projection, reconstruction, Frobenius norm |
| **Images**         | OpenCV: reading and converting the photos              |
| **Distances**      | scikit-learn: Euclidean distance and cosine similarity |
| **Figures**        | Matplotlib                                             |

## Dataset and credits

- **Faces:** the [ORL Database of Faces](https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html) by AT&T Laboratories Cambridge. 40 people, 10 grayscale photos each, 112 × 92 pixels, taken with different lighting, expressions and details such as glasses.
- **Method:** M. Turk and A. Pentland, _Eigenfaces for Recognition_, Journal of Cognitive Neuroscience, 1991.
- **Course:** Mathematics for Machine Learning, Harokopio University of Athens, winter semester 2025–26.

<div align="center">
<br>
<sub>Built by <a href="https://kotsaras.dev">Konstantinos Kotsaras</a></sub>
</div>
