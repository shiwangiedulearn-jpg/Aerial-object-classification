# Aerial Vision AI

An AI-powered aerial image analysis system that classifies images as
**Bird** or **Drone** using a custom Convolutional Neural Network (CNN),
and detects and localizes individual birds and drones using a fine-tuned
**YOLOv8** object detection model.

## Live Demo

**Streamlit App:** [Open Aerial Vision AI](https://aerial-vision-ai.streamlit.app/)

> Replace `<YOUR_STREAMLIT_APP_URL>` with your deployed Streamlit
> Community Cloud URL.

## Project Overview

Aerial Vision AI combines two deep-learning approaches for aerial image
analysis:

-   **CNN Image Classification:** Predicts whether an uploaded image
    contains a bird or a drone and returns class probabilities and a
    confidence score.
-   **YOLOv8 Object Detection:** Detects individual birds and drones,
    draws bounding boxes, and reports each detection's class and
    confidence.

The application provides a Streamlit interface with a dashboard, dataset
overview, prediction pages, model evaluation, and model comparison.

## Features

-   Bird-versus-drone image classification with a custom CNN.
-   Bird and drone object detection with fine-tuned YOLOv8.
-   Upload images in JPG, JPEG, or PNG format.
-   View CNN class probabilities and prediction confidence.
-   Adjust the YOLO detection confidence threshold.
-   View annotated detection images, object counts, and bounding-box
    details.
-   Explore dataset statistics and model evaluation metrics.
-   Compare the capabilities of classification and object detection
    models.
-   Dark-themed Streamlit user interface.

## Models and Technologies

  Component          Technology
  ------------------ ---------------------------
  CNN framework      PyTorch
  Object detection   Ultralytics YOLOv8
  Image processing   Pillow, NumPy, OpenCV
  Data handling      Pandas
  Visualizations     Plotly
  Application        Streamlit
  Deployment         Streamlit Community Cloud

### 1. Custom CNN Classifier

A custom CNN was developed to classify images into two classes:

-   Bird
-   Drone

The CNN uses convolutional layers, ReLU activation, max pooling,
adaptive average pooling, and a fully connected output layer.

**Input image size:** 416 × 416 RGB

**Test results:**

  Metric              Result
  ----------------- --------
  Test accuracy       77.67%
  Bird precision         73%
  Bird recall            97%
  Bird F1-score          83%
  Drone precision        93%
  Drone recall           53%
  Drone F1-score         68%

**Test confusion matrix:**

  Actual / Predicted     Bird   Drone
  -------------------- ------ -------
  Bird                    117       4
  Drone                    44      50

The results show that the classifier recognizes birds more reliably than
drones on the test set. In particular, drone recall is an area for
future improvement.

### 2. YOLOv8 Object Detector

A pretrained YOLOv8n model was fine-tuned on the bird-and-drone
detection dataset. It predicts object classes and bounding-box
coordinates.

**Input image size:** 416 × 416

**Test results:**

  Metric        Overall
  ----------- ---------
  Precision      85.10%
  Recall         76.20%
  mAP50          80.98%
  mAP50-95       51.50%

**Class-wise results:**

  Class     Precision   Recall   mAP50   mAP50-95
  ------- ----------- -------- ------- ----------
  Bird          79.8%    63.8%   70.1%      42.6%
  Drone         90.4%    88.5%   91.8%      60.4%

CNN accuracy and YOLO detection metrics evaluate different tasks and
should not be interpreted as directly equivalent.

## Dataset

### CNN Classification Dataset

The classification dataset contains 3,319 images.

  Split               Bird       Drone       Total
  ------------ ----------- ----------- -----------
  Train              1,414       1,248       2,662
  Validation           217         225         442
  Test                 121          94         215
  **Total**      **1,752**   **1,567**   **3,319**

### YOLO Detection Dataset

  Split             Images
  ------------ -----------
  Train              2,728
  Validation           448
  Test                 224
  **Total**      **3,400**

The YOLO dataset uses YOLO-format annotations with normalized
bounding-box coordinates and two classes: Bird and Drone.

> The original CNN image dataset is not required for deployed inference.
> The deployed app uses the saved CNN model weights. The dashboard
> displays the recorded CNN dataset statistics when the original `data/`
> directory is not included in the deployment repository.

## Application Pages

1.  **Dashboard** --- Project overview and key dataset/model metrics.
2.  **Datasets** --- CNN and YOLO dataset statistics and information.
3.  **CNN Classification** --- Upload an image and obtain a Bird/Drone
    classification with probabilities.
4.  **YOLO Detection** --- Upload an image, adjust the confidence
    threshold, and view bounding boxes and detection details.
5.  **Model Evaluation** --- Review CNN and YOLO test metrics and the
    CNN confusion matrix.
6.  **Model Comparison** --- Compare the models' metrics, tasks, and
    outputs.

## Project Structure

``` text
Aerial-Vision-AI/
│
├── app.py
├── model.py
├── aerial_cnn_best.pth
├── requirements.txt
├── packages.txt
│
├── utils/
│   ├── cnn_predict.py
│   └── yolo_predict.py
│
├── yolo_dataset/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   ├── test/
│   │   ├── images/
│   │   └── labels/
│   └── data.yaml
│
└── runs/
    └── detect/
        └── bird_drone_yolov8n/
            └── weights/
                └── best.pt
```

The CNN training dataset (`data/`) was used during model development. It
does not need to be present in the deployed repository for image
inference.

## Run Locally

### 1. Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Aerial-Vision-AI
```

### 2. Create and activate a virtual environment

``` bash
python -m venv venv
```

Windows:

``` bash
venv\Scripts\activate
```

Linux/macOS:

``` bash
source venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Check model files

Make sure the following trained weights are available at the paths
expected by the application:

``` text
aerial_cnn_best.pth
runs/detect/bird_drone_yolov8n/weights/best.pt
```

### 5. Start the application

``` bash
streamlit run app.py
```

The application will open in your browser at the local Streamlit address
shown in the terminal.

## Deployment

The application is deployed using Streamlit Community Cloud.

1.  Push the project to a GitHub repository.
2.  Open [Streamlit Community Cloud](https://share.streamlit.io/).
3.  Connect the GitHub repository.
4.  Select the deployment branch.
5.  Set `app.py` as the main file.
6.  Deploy the application.

`requirements.txt` contains the Python dependencies. `packages.txt` can
be used for required Linux system packages.

Ensure the trained model weight files are available to the deployed app.
GitHub does not accept individual files larger than 100 MB; use an
appropriate model-file hosting or Git LFS workflow if a weight file
exceeds that limit.

## Limitations and Future Improvements

-   Improve CNN drone recall by experimenting with data augmentation,
    class balancing, and model architecture.
-   Expand and diversify the dataset to improve performance on small,
    distant, and visually challenging objects.
-   Evaluate the models on additional real-world aerial images.
-   Optimize model inference time and memory usage for
    resource-constrained deployment.
-   Add further evaluation visualizations and error analysis.

## Acknowledgements

-   [PyTorch](https://pytorch.org/)
-   [Ultralytics YOLO](https://docs.ultralytics.com/)
-   [Streamlit](https://streamlit.io/)
-   [Plotly](https://plotly.com/python/)

------------------------------------------------------------------------

**Aerial Vision AI** --- Bird and Drone Classification & Detection.
