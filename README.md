# Machine Learning Assignment 3

## Time of Day Classification from Travel Images

This project is part of Machine Learning Assignment 3. The goal is to classify travel destination images based on the time of day shown in each image.

The selected machine learning task is a multi-class image classification problem. Given a travel image, the model predicts one of the following classes:

* Morning
* Afternoon
* Evening
* Night

The project includes data preprocessing, exploratory data analysis, a KNN baseline model, two proposed machine learning models, and error analysis for the best-performing model.

---

## Project Description

The dataset was collected during Phase 1 of the assignment and contains travel destination image URLs with related metadata. In this project, the image URLs are used to download the images locally. Then, the downloaded images are used to train and evaluate different classification models.

The main objective is to study how well machine learning models can predict the time of day from visual features such as lighting, shadows, sky color, and scene appearance.

This task is challenging because some classes can look visually similar. For example, Morning and Afternoon images may have similar lighting conditions, while Evening and Night images may sometimes overlap depending on brightness and scene content.

---

## Project Structure

```text
machine-learning-assignment-3/
├── data/
│   └── all_student_final_data.csv
│
├── src/
│   ├── download_images.py
│   ├── eda.py
│   ├── knn_baseline.py
│   ├── svm_model.py
│   ├── cnn_model.py
│   └── error_analysis.py
│
├── report/
│   └── ML_ASS3.pdf
│
├── README.md
└── .gitignore
```

After running `download_images.py`, the following files and folders will be created automatically:

```text
machine-learning-assignment-3/
├── data/
│   ├── all_student_final_data.csv
│   └── dataset_with_images.csv
│
├── images/
│   ├── img_000000.jpg
│   ├── img_000001.jpg
│   └── ...
│
└── outputs/
    └── generated result files
```

---

## Dataset

The original dataset is stored in:

```text
data/all_student_final_data.csv
```

This file contains the collected travel destination data, including image URLs and metadata.

The file:

```text
data/dataset_with_images.csv
```

is generated automatically after running:

```bash
python src/download_images.py
```

This generated CSV contains the original data plus an additional column named `image_path`, which points to the downloaded image location inside the `images/` folder.

---

## Important Note

Before running any model or analysis script, you must first run:

```bash
python src/download_images.py
```

This step downloads the images and creates:

```text
images/
data/dataset_with_images.csv
```

The other scripts depend on `dataset_with_images.csv` and the downloaded images. If this step is skipped, the other scripts will not run correctly.

---

## Requirements

Install the required Python libraries using:

```bash
pip install numpy pandas matplotlib pillow requests scikit-learn torch torchvision
```

The project uses the following main libraries:

* `pandas`
* `numpy`
* `matplotlib`
* `Pillow`
* `requests`
* `scikit-learn`
* `torch`
* `torchvision`

---

## How to Run the Project

Run the scripts in the following order.

### 1. Download Images

```bash
python src/download_images.py
```

This script reads:

```text
data/all_student_final_data.csv
```

Then it downloads the images from the `image_url` column and saves them inside:

```text
images/
```

It also creates:

```text
data/dataset_with_images.csv
```

which is used by the rest of the project.

---

### 2. Run Exploratory Data Analysis

```bash
python src/eda.py
```

This script performs basic exploratory data analysis.

It does the following:

* Loads `dataset_with_images.csv`
* Cleans and normalizes the `time_of_day` labels
* Keeps the four main classes: Morning, Afternoon, Evening, and Night
* Prints the cleaned class distribution
* Plots the time-of-day class distribution
* Shows a sample of downloaded images for visual inspection
* Saves the class distribution plot inside the `outputs/` folder

---

### 3. Run the KNN Baseline Model

```bash
python src/knn_baseline.py
```

This script implements the required nearest neighbor baseline model.

It does the following:

* Loads the generated dataset
* Loads each image from the `images/` folder
* Resizes images to 64×64
* Converts images to grayscale
* Flattens image pixels into feature vectors
* Normalizes pixel values to the range `[0, 1]`
* Trains and evaluates KNN using:

  * `k = 1`
  * `k = 3`
* Reports accuracy, classification report, and confusion matrix
* Saves the results inside:

```text
outputs/knn_results.txt
```

---

### 4. Run the SVM Model

```bash
python src/svm_model.py
```

This script trains a Support Vector Machine model as one of the proposed machine learning models.

It does the following:

* Loads and preprocesses images
* Converts images into flattened feature vectors
* Standardizes the features
* Applies PCA to reduce dimensionality
* Trains an SVM model with an RBF kernel
* Tunes the hyperparameter `C` using four values:

```text
0.1, 1, 10, 100
```

* Reports accuracy, classification report, and confusion matrix for each value of `C`
* Selects the best SVM configuration
* Saves results inside:

```text
outputs/svm_results.txt
```

---

### 5. Run the CNN Model

```bash
python src/cnn_model.py
```

This script trains a Convolutional Neural Network as the second proposed model.

It does the following:

* Loads images directly as RGB images
* Resizes images to 128×128
* Applies simple data augmentation during training
* Trains a CNN with convolutional, pooling, dropout, and fully connected layers
* Tunes the learning rate using four values:

```text
0.01, 0.005, 0.001, 0.0001
```

* Reports test accuracy and confusion matrix for each learning rate
* Selects the best CNN learning rate
* Saves results inside:

```text
outputs/cnn_results.txt
```

---

### 6. Run Error Analysis

```bash
python src/error_analysis.py
```

This script analyzes the behavior of the best-performing CNN model.

It does the following:

* Trains the CNN using the selected best learning rate
* Evaluates the model on the test set
* Prints the confusion matrix and classification report
* Finds misclassified test examples
* Displays examples where the model prediction was incorrect
* Helps identify common error patterns, such as confusion between visually similar classes

---

## Models Used

### 1. KNN Baseline

The KNN baseline uses raw image pixels as features. Images are resized, optionally converted to grayscale, flattened, and classified using Euclidean distance.

This model is simple and useful as a reference point for comparing more advanced models.

### 2. Support Vector Machine

The SVM model uses flattened image features with standardization and PCA. PCA reduces the feature dimension before training, which makes the SVM more efficient and helps reduce noise.

An RBF kernel is used to allow non-linear decision boundaries.

### 3. Convolutional Neural Network

The CNN model learns visual features directly from the image pixels. Unlike KNN and SVM, it does not rely only on flattened pixel vectors. Instead, it uses convolutional layers to capture spatial patterns in the images.

This makes the CNN more suitable for image classification tasks.

---

## Evaluation Metrics

The models are evaluated using:

* Accuracy
* Classification report
* Confusion matrix

These metrics help compare the performance of the baseline model and the proposed models.

Accuracy gives the overall percentage of correct predictions. The classification report gives more detailed per-class results. The confusion matrix helps identify which classes are commonly confused.

---

## Output Files

When the scripts are executed, an `outputs/` folder is created automatically. It may contain files such as:

```text
outputs/time_of_day_distribution.png
outputs/knn_results.txt
outputs/svm_results.txt
outputs/cnn_results.txt
```

These files are generated by the code and can be used for reviewing results or supporting the final report.

---

## Report

The final report is included in:

```text
report/ML_ASS3.pdf
```

The report summarizes:

* The selected learning task
* Data preprocessing and EDA
* Baseline model results
* Proposed model results
* Hyperparameter tuning
* Error analysis
* Conclusions and limitations

---

## Main Findings

The project shows that predicting time of day from travel images is possible, but challenging due to class imbalance and visual similarity between classes.

The KNN model provides a simple baseline. The SVM model improves the classical machine learning approach by using PCA and an RBF kernel. The CNN model performs best overall because it can learn image features directly from the visual data.

Common errors occur between visually similar categories, especially Morning vs Afternoon and Evening vs Night.

---

## Notes

The `images/` folder and `dataset_with_images.csv` are generated by running `download_images.py`.

If they are not included in the repository, run:

```bash
python src/download_images.py
```

before running any other script.
