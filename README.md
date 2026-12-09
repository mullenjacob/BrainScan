# BrainScan: Brain Tumor MRI Classifier

**Author:** Jacob Mullen

BrainScan is a PyTorch classifier that looks at a brain MRI image and predicts one of four classes: **glioma**, **meningioma**, **pituitary tumor** or **no tumor**. It uses transfer learning from ImageNet-pretrained networks, trained on about 15,000 MRI images from two public datasets, and shows a **Grad-CAM++** heatmap of the region that drove each prediction. It flags uncertain results instead of presenting every answer as equally reliable, and it runs fully offline on an **NVIDIA Jetson Orin Nano**, so no image leaves the device. Through this project I earned the **NVIDIA Jetson AI Specialist** certification.

> **Research and education project, not a medical device.** It is not clinically validated and must not be used for medical decisions.

![BrainScan predicting meningioma with a Grad-CAM++ overlay](docs/screenshot_prediction.png)

## How it works

![BrainScan architecture](docs/architecture.svg)

1. **Input check:** a simple rule-based guard rejects uploads that clearly are not MRI scans (colour photos, screenshots) and shows an example of what is expected.
2. **Classifier:** an ImageNet-pretrained backbone (MobileNetV3 Small by default; MobileNetV3 Large, ResNet18 and EfficientNet-B0 are one line away in `config.yaml`) fine-tuned on the four classes at 320 × 320 pixels. Training uses a stratified validation split, mild augmentation, label smoothing, class weighting and early stopping; prediction averages the image and its left-right mirror.
3. **Explanation:** Grad-CAM++ on an intermediate layer (for a finer map than the last layer gives) is turned into a heatmap and boxes over the regions that most influenced the answer. The box shows what the model attended to, not the exact edge of a tumor.
4. **Uncertainty:** each prediction is labelled high, moderate or low confidence from the top probability and its margin over the runner-up; low-confidence results get a warning banner. These thresholds are a cautious judgment call, not a formal calibration.
5. **App:** a Flask web app (upload a scan, get the prediction, per-class confidence and overlay) and a command-line tool, both running on the Jetson or any computer with PyTorch.

## Data

| dataset | used for |
|---|---|
| [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle; combines the figshare, SARTAJ and Br35H collections) | all four classes; its own test split gives the main accuracy |
| [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) (Kaggle; FLAIR images) | glioma vs. no tumor, labelled from the tumor masks; split **by patient** into a training part and a held-out test part |

The FLAIR set was added because the model at first called some FLAIR-style glioma scans "no tumor": the main dataset uses a different MRI sequence. No images are included in this repository; the scripts download them.

## Run it

**Requirements:** Python 3, a Kaggle API token for the downloads (`~/.kaggle/kaggle.json`), and either a Jetson Orin Nano or any computer with PyTorch.

```bash
# 1. Environment
./scripts/setup_jetson.sh                 # on a Jetson: installs the GPU build of PyTorch and the rest
# or, on a laptop/desktop:
pip install torch torchvision && pip install -r requirements.txt

# 2. Data
python scripts/download_dataset.py        # main four-class dataset
python scripts/download_lgg_dataset.py    # FLAIR glioma dataset
python scripts/prepare_lgg_data.py        # label and split it by patient

# 3. Train and evaluate
python src/train.py --config config.yaml  # saves models/best_model.pth, training curves and confusion matrix
python src/evaluate_external.py           # accuracy on the held-out FLAIR patients

# 4. Use it
python src/inference.py --image path/to/scan.jpg --checkpoint models/best_model.pth
python app/server.py --checkpoint models/best_model.pth --port 5000   # then open http://<device-address>:5000
```

On a Jetson, do not install PyTorch from `requirements.txt` or with plain `pip install torch`: that build cannot use the Jetson's GPU. `setup_jetson.sh` handles this and prints a fallback link if your JetPack version differs. `src/export_onnx.py` optionally exports the model to ONNX.

## Evaluation results

| test set | accuracy |
|---|---|
| test split of the main Brain Tumor MRI Dataset (four classes) | about **96 %** |
| held-out test patients of the FLAIR dataset (glioma vs. no tumor) | about **90 %** |

FLAIR images from other patients were part of training, so the 90 % shows how well the model handles FLAIR scans from new patients, not scans of a type it had never seen. The FLAIR result rose from about 87 % to about 90 % over the course of the changes described above (adding FLAIR training data, then raising the input size from 224 to 320 pixels); the larger input also fixed a pituitary case whose Grad-CAM++ box had landed on a watermark. Accuracy on the main test split stayed about the same. The upload path was also tested with oversized, corrupted, greyscale, transparent and missing files, and handled each without crashing.

Video walkthrough: [Google Drive](https://drive.google.com/file/d/1uecqbxLhXHa_gUH5TvC-DrDoScGwsmU6/view?usp=sharing)

## Limitations

- Not a medical device; not clinically validated.
- Single 2D slices only, from public datasets of already-diagnosed tumors; it says nothing about early or subtle tumors, which need multiple sequences, contrast and expert review.
- The main dataset merges older public collections, and many other "brain tumor MRI" datasets online repackage the same images, so near-duplicates can inflate test accuracy.
- The FLAIR dataset covers only glioma and no tumor; there are no FLAIR meningioma or pituitary examples.
- Grad-CAM++ boxes show what the model attended to; they can land on shortcuts (such as asymmetry or a watermark) and are not tumor outlines.
- The input guard and the confidence thresholds are simple rules, not trained or calibrated models.

## Repository layout

| path | contents |
|---|---|
| `src/` | dataset loading, model, training, inference, Grad-CAM++, input guard, external evaluation, ONNX export |
| `app/` | Flask web app and its page |
| `scripts/` | dataset download and preparation, Jetson setup |
| `config.yaml` | all training settings |
| `docs/` | architecture diagram and screenshot |
| `models/` | trained checkpoints are written here (not committed) |

## Credits

- Brain Tumor MRI Dataset by Masoud Nickparvar (Kaggle), built from the figshare, SARTAJ and Br35H collections.
- LGG MRI Segmentation dataset by Mateusz Buda (Kaggle), from Buda et al., *Computers in Biology and Medicine*, 2019, based on The Cancer Imaging Archive.
- Grad-CAM++: Chattopadhyay et al., WACV 2018.
- PyTorch and torchvision (pretrained backbones), Flask, OpenCV, scikit-learn and ONNX Runtime; NVIDIA JetPack on the Jetson Orin Nano.
