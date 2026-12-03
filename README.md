# Lung Disease Classification from Chest X-Rays Using ConvNeXt

A lightweight **ConvNeXt-Nano** model with **Coordinate Attention** that classifies chest X-rays into 4 classes, with **CLAHE-based lung masking** for better feature extraction.

This work accompanies the paper *"Lung Disease Classification from Chest X-Rays Using ConvNeXt with Coordinate Attention on the COVID-19 Radiography Dataset"*, published in the Proceedings of the 8th International Conference on Inventive Material Science and Applications (ICIMA 2026), IEEE.

## Overview

- **Task:** Multi-class classification of lung conditions from chest X-ray images
- **Classes (4):** COVID, Lung Opacity, Normal, Viral Pneumonia
- **Data:** 21K+ chest X-ray images ([COVID-19 Radiography Dataset](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database))
- **Model:** ConvNeXt-Nano (lightweight) + Coordinate Attention
- **Result:** **84% accuracy**, a **4% improvement** over a ConvNeXt-Tiny transfer learning baseline

## Approach

1. **Preprocessing:** automated data preprocessing with CLAHE-based masking to focus the model on lung regions and improve feature extraction.
2. **Augmentation:** data augmentation to improve generalization.
3. **Model:** ConvNeXt-Nano backbone with Coordinate Attention, which captures positional information along both spatial directions.
4. **Training:** class-weighted training to handle class imbalance.
5. **Evaluation:** ablation studies to measure each component's contribution, compared against a ConvNeXt-Tiny transfer learning baseline.

## Pipeline

```
Chest X-ray  ->  CLAHE + lung masking  ->  Augmentation  ->  ConvNeXt-Nano + Coordinate Attention  ->  4-class prediction
```

## Repository Contents

| File | Description |
|---|---|
| `ConvNeXt_Lung.ipynb` | End-to-end Python notebook: preprocessing, model, training, evaluation |

## How to Run

1. Download the COVID-19 Radiography Dataset from Kaggle (link above).
2. Open `ConvNeXt_Lung.ipynb` in Google Colab or Jupyter.
3. Set `DATASET_PATH` in the notebook to the folder containing the four class directories (`COVID`, `Lung_Opacity`, `Normal`, `Viral Pneumonia`), each with `images/` and `masks/` subfolders.
4. Run all cells from top to bottom.

**Requirements:** Python 3, TensorFlow/Keras, OpenCV, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn.

## Results

| Model | Accuracy |
|---|---|
| ConvNeXt-Tiny (transfer learning baseline) | about 80% |
| **ConvNeXt-Nano + Coordinate Attention (ours)** | **84%** |

## Citation

If you use this work, please cite:

> N. G. Thanubuddu et al., "Lung Disease Classification from Chest X-Rays Using ConvNeXt with Coordinate Attention on the COVID-19 Radiography Dataset," *Proc. 8th International Conference on Inventive Material Science and Applications (ICIMA 2026)*, IEEE, 2026.

## Author

**Naga Gowthami Thanubuddu**
[GitHub](https://github.com/gow28)
