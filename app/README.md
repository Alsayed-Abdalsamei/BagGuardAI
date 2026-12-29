# BagGuard AI: Web Application

A Flask application that runs both trained models on an uploaded X-ray image. For installation, see the [main README](../README.md#quick-start).

## Processing steps

1. Check that the upload is a valid PNG or JPG image, up to 20 MB.
2. Run Mask R-CNN and keep detections with a score of at least `0.50`.
3. Crop each detected item from the original image with a 10% margin, as in training.
4. Classify all crops with ResNet50 + CBAM and keep the top three classes.
5. Mark an item as **Needs review** if the two models disagree or the classifier confidence is below `0.80`.

Both models load once, when the application starts. If a weights file is missing or does not match the architecture, the application stops with a clear error.

## Settings (`config.py`)

| Setting | Default | Purpose |
|---|---|---|
| `DETECTION_THRESHOLD` | `0.50` | Minimum detection score |
| `REVIEW_THRESHOLD` | `0.80` | Classifier confidence below this needs review |
| `CROP_MARGIN` | `0.10` | Margin around each crop |
| `STATUS` | Per class | Display level: Safe, Suspicious, or Dangerous |

`CLASSES` must keep the order used in training.

## API

| Method | URL | Purpose |
|---|---|---|
| POST | `/api/inspection/analyze` | Upload an image (form field `image`) and analyze it |
| GET | `/api/inspection/{id}` | Get the results as JSON |
| GET | `/api/inspection/{id}/image` | Get the uploaded image |
| GET | `/api/inspection/{id}/crop/{object_id}` | Get the crop of one item |
| GET | `/api/inspection/{id}/report.png` | Download the image with the results drawn on it |
| POST | `/api/inspection/{id}/decision` | Save the operator's decision |

Uploaded images are saved in `uploads/` and results in `bagguard.db`. Both are local and excluded from Git.
