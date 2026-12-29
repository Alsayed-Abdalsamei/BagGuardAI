# BagGuard AI

**Detecting, segmenting, and classifying prohibited items in baggage X-ray images**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?logo=flask&logoColor=white)

BagGuard AI helps a security officer inspect baggage X-ray images. The officer uploads a scan, and the system shows where each prohibited item is, outlines its shape, names its class, and flags uncertain results for review. The officer makes the final decision.

![Inspection results page](assets/app_results.jpg)

## Contents

- [Problem and objectives](#problem-and-objectives)
- [How the system works](#how-the-system-works)
- [Dataset](#dataset)
- [Models](#models)
- [Results](#results)
- [Web application](#web-application)
- [Installation](#installation)
- [Reproducing the training](#reproducing-the-training)
- [Project structure](#project-structure)
- [Limitations and future work](#limitations-and-future-work)
- [Team](#team)
- [References](#references)

## Problem and objectives

Inspecting X-ray scans by eye is tiring. Items overlap, appear at any angle, and can be hidden by ordinary objects. The project has three objectives:

1. **Locate and outline** 12 classes of prohibited items in full baggage images, measured by mAP.
2. **Classify** each item, and measure how much a pretrained network improves Macro F1 over a CNN trained from scratch.
3. **Combine** the models in a web application that shows results clearly and flags uncertain ones.

## How the system works

```mermaid
flowchart LR
    A[Full X-ray image] --> B[Mask R-CNN]
    B -->|Box, mask, class| C[Crop each item]
    C --> D[ResNet50 + CBAM]
    D -->|Second opinion| E[Officer review]
```

**Why two models?** Mask R-CNN searches the whole image and answers *where* an item is. ResNet50 + CBAM sees only the cropped item and gives a second opinion on *what* it is. If they disagree, or if the classifier's confidence is below 80%, the item is marked **Needs review**.

## Dataset

The project uses [PIDray](https://huggingface.co/datasets/Voxel51/PIDray), a public dataset of baggage X-ray images. This version has 9,482 images, each with one annotated item: a class, a bounding box, and a polygon around its shape.

![One sample from each class with its box and polygon](assets/dataset_samples.png)

### Classes

| Class | Images | Class | Images | Class | Images |
|---|---:|---|---:|---|---:|
| Powerbank | 1,347 | Knife | 928 | HandCuffs | 436 |
| Hammer | 1,288 | Pliers | 872 | Bullet | 409 |
| Lighter | 1,230 | Wrench | 714 | Gun | 406 |
| Scissors | 983 | Sprayer | 496 | Baton | 373 |

The classes are imbalanced, so **Macro F1** is reported with accuracy. It gives every class the same weight, which exposes weak results on rare classes.

### Split without repeated bags

| Train | Validation | Test |
|---:|---:|---:|
| 6,593 (70%) | 1,469 (15%) | 1,420 (15%) |

Some bags were scanned more than once. With a random split, almost the same image could appear in both training and testing, which would inflate the results. This is called **data leakage**. To reduce it:

1. Each image was reduced to a 32 × 32 thumbnail and compared with all others.
2. Images with a similarity above 0.87 were placed in one group.
3. `StratifiedGroupKFold` kept each group in a single split while keeping class proportions close.

All models use this same split.

### Data prepared for each task

| Task | Input | Annotation |
|---|---|---|
| Classification | Item crops with a 10% margin | Class folder |
| Detection | Full images | Bounding boxes |
| Segmentation | Full images | Masks built from polygons |

### Preprocessing and augmentation for classification

Crops are resized to 224 × 224 and normalized. Training images also get random crops, horizontal and vertical flips, rotation up to 15°, and brightness and contrast changes. Three choices suit X-ray images:

- **Vertical flip**, because a bag can enter the scanner in any orientation.
- **No color shift**, because X-ray colors carry information about the material.
- **No center crop**, because it would cut the ends of long items such as knives.

## Models

### 1. CNN from scratch (baseline)

The baseline shows what can be learned without pretrained weights. It has four blocks, and the number of channels grows from 32 to 64, 128, and 256.

```text
Block:       [Conv 3x3 -> ReLU] x 2 -> MaxPool
Classifier:  Global Average Pooling -> Linear (12 classes)
```

The second version adds **Batch Normalization**, which stabilizes training, and **Dropout**, which reduces overfitting. The training settings are the same, so the comparison shows the combined effect of these two layers. Each version has about 1.2 million parameters.

### 2. ResNet50 + CBAM

ResNet50 starts from ImageNet weights. A **CBAM** attention block follows each of its four stages and applies two steps:

- **Channel attention:** *which* features matter.
- **Spatial attention:** *where* in the image they matter.

Training has two stages:

| Stage | What is trained | Learning rate |
|---|---|---|
| 1. Feature extraction | CBAM blocks and classifier; the backbone is frozen | 1e-3 |
| 2. Fine-tuning | Also the last ResNet block | 3e-5 for the backbone and first three CBAM blocks, 3e-4 for the last CBAM block and classifier |

A class-weighted loss makes mistakes on rare classes cost more. The model has 24.2 million parameters.

### 3. Mask R-CNN

Mask R-CNN (ResNet50 FPN V2) performs detection and segmentation in one model. It starts from COCO weights, and its final layers are replaced to predict 13 classes: 12 items and the background. The full model is then fine-tuned on complete baggage images.

### Training settings

| Setting | CNN from scratch | ResNet50 + CBAM | Mask R-CNN |
|---|---|---|---|
| Input | 224 × 224 crop | 224 × 224 crop | Full image, resized (512 to 800 px) |
| Optimizer | AdamW | AdamW | AdamW |
| Learning rate | 3e-4 | See stages above | 2e-4 |
| Batch size | 64 | 64 | 4 |
| Epochs | 30 | 20 + 15 | 3 |
| Best weights chosen by | Validation loss | Validation Macro F1 | Validation box mAP |

The best epoch was chosen on validation data, and the test split was used only for the final results. Mask R-CNN used the first 300 validation images for this choice to save time.

## Results

All results are on the 1,420 test images.

### Classification

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| CNN from scratch | 82.54% | 81.42% | 80.27% | 80.10% |
| CNN + BatchNorm + Dropout | 85.70% | 87.02% | 82.96% | 84.02% |
| **ResNet50 + CBAM** | **93.59%** | **93.58%** | **93.24%** | **93.31%** |

- BatchNorm and Dropout raised Macro F1 by 3.9 points.
- ResNet50 + CBAM raised it by a further 9.3 points. This gain comes from the whole setup: a deeper network, pretrained weights, attention, and weighted loss. The effect of CBAM alone was not measured.
- Most of the learning happened in stage 1. Validation Macro F1 was 92.37% after stage 1 and 92.42% after stage 2.

<img src="assets/resnet50_cbam_confusion_matrix.png" alt="Confusion matrix of ResNet50 + CBAM" width="620">

Knife is the hardest class to classify: 113 of 146 knives were identified correctly, and most errors were confusion with Hammer (10) and Lighter (9).

### Detection and segmentation

| Mask R-CNN output | mAP50 | mAP50-95 | mAR100 |
|---|---:|---:|---:|
| Boxes (detection) | 88.84% | 63.44% | 71.01% |
| Masks (segmentation) | 87.97% | 58.99% | 66.93% |

mAP50 accepts a prediction that overlaps the true item by at least 50%. mAP50-95 averages stricter levels, so it is always lower or equal. The best weights came from epoch 2, because validation mAP fell in epoch 3.

<img src="assets/maskrcnn_samples.png" alt="Ground truth and Mask R-CNN predictions on four test images" width="480">

*Ground truth on the left, prediction on the right. The last row shows a missed item.*

### Results for each class

| Class | CNN F1 | ResNet50 + CBAM F1 | Mask R-CNN box AP50-95 |
|---|---:|---:|---:|
| Baton | 73.2% | 92.1% | 57.6% |
| Bullet | 79.6% | 93.8% | 53.4% |
| Gun | 90.2% | 94.7% | 72.1% |
| Hammer | 85.1% | 94.6% | 79.1% |
| HandCuffs | 90.2% | 95.7% | 67.2% |
| Knife | 74.1% | 82.8% | 36.1% |
| Lighter | 87.9% | 93.7% | 40.9% |
| Pliers | 91.5% | 97.7% | 77.3% |
| Powerbank | 96.7% | 98.5% | 69.2% |
| Scissors | 88.0% | 94.9% | 68.6% |
| Sprayer | 82.4% | 92.0% | 70.8% |
| Wrench | 69.3% | 89.2% | 69.0% |

The CNN column is the version with BatchNorm and Dropout. F1 and AP measure different tasks, so compare them down each column, not across. The classifier was tested on crops from the true boxes; its accuracy on crops from Mask R-CNN may differ.

<details>
<summary><b>Training curves and CNN feature maps</b></summary>

**CNN from scratch and CNN + BatchNorm + Dropout**

<img src="assets/cnn_training_curves.png" alt="Training curves of the two CNN models" width="700">

**ResNet50 + CBAM**

<img src="assets/resnet50_cbam_training_curves.png" alt="Training curves of ResNet50 + CBAM" width="800">

**Mask R-CNN**

<img src="assets/maskrcnn_training_curves.png" alt="Training curves of Mask R-CNN" width="700">

**What the CNN sees:** early layers respond to edges, and deeper layers respond to larger regions.

<img src="assets/cnn_feature_maps.png" alt="Feature maps from early, middle and deep CNN layers" width="700">

</details>

## Web application

The Flask application runs both models on an uploaded image.

![New inspection page](assets/app_new_inspection.jpg)

- Upload a PNG or JPG image up to 20 MB.
- View boxes, masks, and labels, and show or hide each one.
- Select an item to see its crop, confidence, and top three classes.
- Confirm, correct, or reject each result.
- Save the final decision, and export the report as JSON or an image.

Settings and API endpoints are described in [`app/README.md`](app/README.md).

## Installation

You need Python 3.10 or later. A GPU is optional.

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR_USERNAME/BagGuard-AI.git
   cd BagGuard-AI
   ```

2. Create a virtual environment and install the packages:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   # source .venv/bin/activate   # Linux or macOS
   pip install -r requirements.txt
   ```

3. Download these two files from the [Releases page](../../releases) and place them in `app/models/`:

   - `maskrcnn_best.pt`
   - `03_resnet50_cbam_stage2_best.pt`

4. Start the application:

   ```bash
   cd app
   python app.py
   ```

5. Open <http://127.0.0.1:5000>. The page styles load from the internet, so a connection is needed.

## Reproducing the training

Open the notebooks in Google Colab with a GPU and run them in this order:

| Notebook | What it does |
|---|---|
| [`01_BagGuard_Data_Preparation`](notebooks/01_BagGuard_Data_Preparation.ipynb) | Downloads and explores PIDray, groups similar images, and exports the split, crops, boxes, and masks |
| [`02_BagGuard_CNN`](notebooks/02_BagGuard_CNN.ipynb) | Trains and compares the two CNN versions |
| [`03_Classifiers_Attention`](notebooks/03_Classifiers_Attention.ipynb) | Trains ResNet50 + CBAM in two stages |
| [`04_MaskRCNN`](notebooks/04_MaskRCNN.ipynb) | Fine-tunes and tests Mask R-CNN |

The dataset is not stored in this repository. Notebook 01 downloads it and saves the prepared version to Google Drive for the other notebooks. Adjust the Drive paths if your folders differ, and check the PIDray terms of use before sharing the data.

## Project structure

```text
BagGuard-AI/
├── notebooks/                  Data preparation and model training
├── app/
│   ├── ai/                     Detection, classification, and drawing
│   ├── models/                 Place the model weights here
│   ├── static/  templates/     User interface
│   ├── app.py                  Pages and API
│   ├── config.py               Classes and thresholds
│   └── storage.py              Saved inspections (SQLite)
├── assets/                     Images used in this README
├── requirements.txt            Application packages
└── requirements-notebooks.txt  Notebook packages
```

**Tools:** PyTorch, Torchvision, FiftyOne, scikit-learn, TorchMetrics, OpenCV, Flask, SQLite, Google Colab.

## Limitations and future work

| Limitation | Next step |
|---|---|
| All images come from the "easy" part of PIDray | Test on harder images with hidden items |
| There are no bags without prohibited items, so false alarms on clean bags were not measured | Add clean bags and measure the false alarm rate |
| Each image has one annotated item, although some contain others. The application can show several items, but this was not measured | Annotate and test images with several items |
| The effect of CBAM alone is unknown | Train ResNet50 without CBAM under the same settings |
| Inference speed was not measured | Measure the time for each image |

The models can miss or misclassify items. In the first screenshot, the gun is labeled as a hammer, although the system still marks it as dangerous and asks for review. **No detection does not mean that a bag is safe.** This is a student project, not a certified security system.

## Team

| Member | Contribution |
|---|---|
| Alsayed Abdalsamee (team leader) | Data preparation and split, CNN from scratch, BatchNorm and Dropout, repository |
| Ahmed Karem | ResNet50 + CBAM, transfer learning, error analysis |
| Ahmed Ashraf | Mask R-CNN detection and segmentation |
| Ahmed Morsy | Model integration and web application |

**Course:** Convolutional Neural Networks for Visual Recognition (MI411), Faculty of Artificial Intelligence, Menoufia University, 2026/2027.

## References

1. B. Wang et al. *Towards Real-World Prohibited Item Detection: A Large-Scale X-ray Benchmark.* ICCV 2021.
2. K. He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.
3. S. Woo et al. *CBAM: Convolutional Block Attention Module.* ECCV 2018.
4. K. He et al. *Mask R-CNN.* ICCV 2017.
