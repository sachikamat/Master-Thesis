# A Controlled Evaluation Framework for Class Imbalance Handling in Facial Expression Recognition

Code and notebooks for my Master's thesis in Artificial Intelligence at BTU Cottbus-Senftenberg.

## Overview

Facial expression recognition datasets are often heavily imbalanced. FER2013, a seven-class dataset, has roughly 436 training images for disgust compared to several thousand for the largest classes. This thesis is a structured ablation study of how different imbalance-handling strategies affect performance on FER2013.

To keep the comparison fair, every condition uses the same ResNet-50 backbone (ImageNet pretrained, frozen) and the same hyperparameters. These were tuned once on the baseline with Keras Tuner and then fixed. Each notebook changes exactly one variable. Macro F1 is the primary metric, since accuracy hides poor performance on small classes.

## Conditions

- Baseline (frozen pretrained backbone)
- Class-weighted cross-entropy (CWCE)
- Global data augmentation (Global DA)
- Random oversampling (RO)
- Targeted data augmentation of minority classes (TDA)
- Global DA + CWCE
- TDA + CWCE

## Results

Conditions are ranked by macro F1 on the FER2013 test set.

| Condition | Accuracy (%) | Macro F1 | Disgust F1 |
|-----------|--------------|----------|------------|
| CWCE (best) | 60.34 | 0.5849 | 0.56 |
| Random oversampling | 59.24 | 0.5808 | 0.61 |
| Global DA | 60.88 | 0.5800 | 0.51 |
| Baseline | 60.53 | 0.5784 | 0.52 |
| Global DA + CWCE | 60.27 | 0.5767 | 0.52 |
| TDA | 60.11 | 0.5746 | 0.51 |
| TDA + CWCE | 54.49 | 0.4948 | 0.20 |

**Key findings**

- No strategy meaningfully improved on the baseline. Six of the seven conditions fall within 0.0103 macro F1 of each other.
- Disgust, the target minority class, is the only class whose F1 changes substantially across conditions (range of 0.41). All other classes stay within 0.08.
- Random oversampling helped disgust most (F1 from 0.52 to 0.61).
- Combining strategies did not help. Both combined conditions scored below the baseline and below their isolated components.
- TDA + CWCE failed clearly. Disgust recall rose to 67.6%, the highest of any condition, but precision collapsed to 11.8% because many samples from other classes (mainly sad and angry) were predicted as disgust.
- Under augmentation-based strategies, fear increasingly absorbs misclassifications from other classes.

The full analysis, including confusion matrices, is in the thesis PDF.

## Stack

TensorFlow/Keras, tf.data, Keras Tuner. Experiments were run on Kaggle GPUs.

## Repository structure

- One notebook per condition
- `best_hp.json`: the shared hyperparameters used by all conditions
- Documented pipeline for data loading and evaluation

Large files (dataset, tuner results, saved models) are excluded via `.gitignore`. FER2013 must be downloaded separately.

## Thesis

The final PDF is available in the Releases section of this repository.
