# Brain Tumor MRI Segmentation

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Segmentation Models](https://img.shields.io/badge/Segmentation_Models_PyTorch-005571?style=for-the-badge&logo=pytorch&logoColor=white)
![TorchMetrics](https://img.shields.io/badge/TorchMetrics-792EE5?style=for-the-badge&logo=lightning&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Albumentations](https://img.shields.io/badge/Albumentations-FF6F00?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

Segmentation of brain tumors in MRI scans using a U-Net++ model with a ResNet50 encoder. The model takes an MRI slice and predicts a pixel-level tumor mask.

## Results

Training stopped by early stopping at epoch 16 of 50 (patience = 7). The best checkpoint is from epoch 9.

| Metric | Value |
|---|---|
| Best validation Dice | 84.84% (epoch 9) |
| Test Dice | 85.37% |
| Train loss at best epoch | 0.0773 |

Validation Dice fluctuated between 71% and 85% across epochs. The best checkpoint was selected on the validation set, and the test set was evaluated once at the end.

## Dataset

[LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) from Kaggle. It contains FLAIR MRI slices (`.tif`) with binary tumor masks from 110 patients, around 3,900 image-mask pairs in total.

Place the patient folders in `data/raw/`:
