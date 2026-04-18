# Speech Emotion Recognition on RAVDESS

This repository contains the final submission package for the Speech Understanding course project. The implemented system performs speech emotion recognition on the RAVDESS speech dataset using mel-spectrogram features and a convolutional neural network (CNN).

The original project proposal discussed a larger comparison against wav2vec 2.0 and CNN-LSTM variants. The code available in the submitted notebook, and therefore the reproducible codebase in this repository, corresponds to the implemented mel-spectrogram CNN baseline only. The final report documents that implemented scope clearly.

## Repository Contents

```text
.
|-- README.md
|-- requirements.txt
|-- ser_project/
|   |-- config.py
|   |-- data.py
|   |-- features.py
|   |-- model.py
|   |-- predict.py
|   |-- reporting.py
|   `-- train.py
|-- notebooks/
|   `-- speech_emotion_recognition_baseline.ipynb
|-- docs/
|   `-- project_proposal.pdf
`-- report/
    |-- main.tex
    |-- main.bib
    |-- cvpr.sty
    |-- preamble.tex
    |-- ieeenat_fullname.bst
    |-- figures/
    `-- project_report_cvpr.pdf
```

## Environment Setup

1. Create and activate a virtual environment.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install the dependencies.

```powershell
pip install -r requirements.txt
```

## How To Reproduce The Experiment

Train the CNN baseline from scratch and automatically download the RAVDESS speech archive:

```powershell
python -m ser_project.train --download
```

The script will:

- download and extract the RAVDESS speech subset into `data/ravdess/`
- create mel-spectrogram features
- split the dataset with an 80/20 stratified train-test split
- train the CNN for 20 epochs
- save the trained model, plots, and metrics under `artifacts/`

Important experiment settings:

- sample rate: `22050`
- clip duration: `3.0` seconds
- mel bins: `128`
- hop length: `512`
- batch size: `32`
- epochs: `20`
- random seed: `42`

## Predict On A Single Audio File

After training, run inference on a `.wav` file:

```powershell
python -m ser_project.predict --audio-file path\to\sample.wav
```

The prediction script prints a JSON object with:

- predicted emotion
- confidence score
- per-class probabilities

## Outputs Written By The Training Script

The training pipeline saves the following artifacts:

- `artifacts/models/speech_emotion_cnn.keras`
- `artifacts/metrics/experiment_summary.json`
- `artifacts/metrics/classification_report.txt`
- `artifacts/metrics/confusion_matrix.json`
- `artifacts/plots/training_accuracy.png`
- `artifacts/plots/training_loss.png`
- `artifacts/plots/confusion_matrix.png`

## Results From The Submitted Notebook

The saved notebook outputs included in this project report the following headline metrics:

- test accuracy: `42.36%`
- test loss: `1.8656`
- macro F1-score: `0.36`
- weighted F1-score: `0.39`
- best validation accuracy during training: `44.10%`

The strongest classes were `disgust`, `surprised`, and `calm`, while `neutral` and `happy` were the hardest classes for the baseline model.

## Report

The CVPR-style report source is in [report/main.tex](report/main.tex), and the compiled PDF is [report/project_report_cvpr.pdf](report/project_report_cvpr.pdf).

To rebuild the PDF locally:

```powershell
cd report
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Notes

- The RAVDESS dataset is not committed to GitHub because of its size; it is downloaded by the training script.
- The original Colab notebook is preserved in `notebooks/` for traceability.
- The report figures were extracted from the submitted notebook outputs so that the written report reflects the actual experiment that was run.
