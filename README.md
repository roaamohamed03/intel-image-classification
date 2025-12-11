# Intel Image Classification Project

## Project Overview
This project classifies images from the Intel dataset into six categories: buildings, forest, glacier, mountain, sea, and street. It uses MobileNetV2 with transfer learning and fine-tuning for better performance.

## Dataset
Datset from kaggle 
link: https://www.kaggle.com/datasets/puneet6060/intel-image-classification 
- Training images: seg_train
- Validation split: 20% of training images
- Test images: seg_test
- Prediction images: seg_pred (optional)

## Approach
1. Data Preprocessing: Rescaling, augmentation (rotation, shift, shear, zoom, horizontal flip)
2. Model: MobileNetV2 (pre-trained), followed by GlobalAveragePooling2D, Dense, and Dropout layers
3. Training:
   - Phase 1: Feature extraction (base model frozen)
   - Phase 2: Fine-tuning (last layers of MobileNetV2 unfrozen)
4. Evaluation: Accuracy, loss plots, confusion matrix, and classification report

## Dependencies
- Python 3.x
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn

## How to Run
1. Place the dataset in the appropriate directories (`seg_train`, seg_test, `seg_pred`)
2. Run the notebook intel_image_classification.ipynb
3. Check the results in the evaluation section
