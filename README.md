A Controlled Evaluation Framework for Class Imbalance Handling in Facial Expression Recognition

This repository contains the code and notebooks for my Master's thesis in Artificial Intelligence at BTU Cottbus-Senftenberg. The thesis is a structured ablation study of how different class imbalance strategies affect facial expression recognition on FER2013, a seven-class dataset with severe imbalance (for example, roughly 436 training images for disgust).

Every condition uses the same ResNet-50 backbone (ImageNet pretrained, frozen) and the same hyperparameters, tuned once on the baseline with Keras Tuner and then fixed. Each notebook changes exactly one variable, and macro F1 is the primary metric.

Conditions evaluated: baseline (frozen pretrained), baseline from scratch, class-weighted cross-entropy, uniform data augmentation, random oversampling, targeted augmentation of minority classes, and combination of targeted data augmentation and class weighted cross entropy loss. 

Stack: TensorFlow/Keras, tf.data, Keras Tuner, run on Kaggle GPUs.

Structure: one notebook per condition, a shared best_hp.json, and a documented pipeline. Large files (dataset, tuner results, saved models) are excluded via .gitignore.
