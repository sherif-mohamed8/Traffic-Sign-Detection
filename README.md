# Traffic Sign Detection

![Python](https://img.shields.io/badge/Python-3670A0?style=flat-square&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

A convolutional neural network in PyTorch that recognises 43 classes of traffic signs, together with a set of classical image processing techniques: thresholding, edge detection and feature extraction.

## Results

Measured on a 20% test split after 10 training epochs, taken from the saved notebook output:

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 97.30% | 97.35% | 97.30% | 97.31% |

> Classes are balanced by duplicating images *before* the split, so copies of one image can appear in both the training and test sets. Expect a lower score on completely new images.

## How it works

1. **Load:** 34,780 images are read and resized to 32×32
2. **Balance:** random oversampling brings every class to 2,010 images (86,430 in total)
3. **Train:** Adam optimiser, learning rate 0.001, cross-entropy loss, batch size 32
4. **Predict:** a helper function shows an image with the name of the recognised sign

### Model architecture

| Stage | Layers |
|---|---|
| Block 1 | Conv 3→16, batch norm, ReLU, max pooling |
| Block 2 | Conv 16→32, batch norm, ReLU, average pooling |
| Block 3 | Conv 32→16, batch norm, ReLU, max pooling |
| Classifier | Linear 256→128, dropout 0.5, linear 128→43 |

### Image processing techniques

The notebook also implements these as separate functions:

- **Preprocessing:** resizing, grayscale conversion, Gaussian noise reduction, CLAHE contrast enhancement
- **Segmentation:** Otsu, block-based automatic, Chow-Kaneko and Cheng-Jin-Kuo thresholding
- **Feature extraction:** Hough circles, ORB keypoints, Canny edges, blob detection

## Getting started

```bash
git clone https://github.com/sherif-mohamed8/Traffic-Sign-Detection.git
cd Traffic-Sign-Detection
pip install torch torchvision opencv-python pillow numpy pandas matplotlib scikit-learn imbalanced-learn jupyter
jupyter notebook "traffic sign detection.ipynb"
```

The dataset is not included. Get traffic sign images from the [GTSRB dataset on Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign), arrange them as below, and replace the `D:\PROJECT\...` paths in the notebook with yours:

```
Dataset/
├── 0/  1/  2/  ...  42/     # One folder of images per class
labels.csv                   # Columns: ClassId, Name
```

Training and prediction expect a CUDA GPU. On a CPU, change `'cuda'` to `'cpu'` in the training and prediction cells.

## Scope

The model classifies images that contain a single sign. It does not locate signs inside a larger scene, and the notebook does not process video.

## Team

- **Sherif Mohamed**: [GitHub](https://github.com/sherif-mohamed8) · [LinkedIn](https://www.linkedin.com/in/sherif-mohamed8)
- **Ahmed Noshy**: [GitHub](https://github.com/NASO7Y) · [LinkedIn](https://www.linkedin.com/in/nos7y/)

The project was first published at [NASO7Y/Traffic-Sign-Detection](https://github.com/NASO7Y/Traffic-Sign-Detection).

## Acknowledgments

- [German Traffic Sign Recognition Benchmark (GTSRB)](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
- [PyTorch](https://pytorch.org/) and [OpenCV](https://opencv.org/)

## Contact

**Sherif Mohamed**, AI Engineer

[GitHub](https://github.com/sherif-mohamed8) · [LinkedIn](https://www.linkedin.com/in/sherif-mohamed8) · [Portfolio](https://sherif-mohamed8.vercel.app/) · [sherif.mohamed82004@gmail.com](mailto:sherif.mohamed82004@gmail.com)
