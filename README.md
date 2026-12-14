# LIGO Gravitational-Wave Anomaly Detection

**Hands-on AI for Physical Science — Final Project**

A notebook-based educational implementation and extension of **GWAK (Gravitational-Wave Anomalous Knowledge)**, a semi-supervised anomaly detection framework for gravitational-wave strain data. This project investigates whether recurrent autoencoders and inter-detector correlations can distinguish gravitational-wave-like transients from detector noise and respond to signal morphologies not included in autoencoder training.

## Project overview

The pipeline processes paired strain signals from LIGO Hanford (H1) and Livingston (L1) at 4096 Hz using 200-sample windows (approximately 49 ms).

- Physics-inspired synthetic noise and waveform generation, whitening, 30–1500 Hz bandpass filtering, and normalization.
- Five class-specific autoencoders: three LSTM-based models for binary black hole (BBH), low-frequency sine-Gaussian (SGLF), and high-frequency sine-Gaussian (SGHF) signals; two dense models for background and glitches.
- Five-stage SNR curriculum learning for signal denoising, with optional loading of saved model weights.
- A 12-dimensional GWAK feature vector: ten reconstruction-based frequency-domain features and two cross-detector correlation features.
- Background timeslide calibration and a linear anomaly metric using the coefficients reported in the reference paper by default.
- Sliding-window anomaly scoring, ROC analysis, and evaluation on unseen synthetic burst morphologies.

## Project extensions

In addition to implementing selected components of the original GWAK methodology, this notebook includes:

1. **Ablation study:** comparison of the full 12-dimensional GWAK score with a correlation-only score to examine the contribution of autoencoder-derived features.
2. **Real LIGO data evaluation:** retrieval of public GWOSC strain data, calibration using an O3a background segment, and event-centered analysis of GW150914 and GW190521.
3. **Practical execution workflow:** vectorized synthetic data generation, cached signal-processing operations, checkpoint loading, and compatibility with Google Colab and local Jupyter environments.

## Repository structure

```text
.
├── README.md
├── 114022553_115031901_Final_Proj.ipynb
└── gwak_models.pt
```

- `114022553_115031901_Final_Proj.ipynb`: complete implementation, experiments, and saved notebook outputs.
- `gwak_models.pt`: PyTorch checkpoint containing the five autoencoder model state dictionaries expected by the notebook.

If the downloaded checkpoint is named `gwak_models(1).pt`, rename it to `gwak_models.pt` before running the notebook.

## Getting started

### Option A — Google Colab

1. Open the notebook in [Google Colab](https://colab.research.google.com/) using **File → Open notebook → GitHub**, or upload the notebook directly.
2. Upload `gwak_models.pt` to the `LIGO` folder in your Google Drive (`MyDrive/LIGO/gwak_models.pt`). Alternatively, upload it to `/content/gwak_models.pt`.
3. Select a GPU runtime if available and run the notebook from top to bottom.
4. Authorize Google Drive access when prompted. The notebook installs GWpy if necessary.

### Option B — Local Jupyter environment

Install the required Python packages:

```bash
python -m pip install notebook numpy scipy matplotlib scikit-learn torch gwpy
```

Place both files in the same directory and launch:

```bash
jupyter notebook
```

Open `114022553_115031901_Final_Proj.ipynb` and run all cells in order. Internet access is required for the real LIGO data experiments.

### Configuration

The first code cell contains the main settings.

| Parameter | Default | Description |
| --- | --- | --- |
| `LOAD_PRETRAINED_MODELS` | `True` | Load the checkpoint if available; otherwise train the models. |
| `FAST_DEV_MODE` | `False` | Set to `True` for a reduced training/evaluation workload. |
| `MODEL_PATH` | Automatically resolved | Path to the model checkpoint. |
| `USE_PAPER_FIGURE8_WEIGHTS` | `True` | Use the reference-paper coefficients rather than fit a new linear SVM. |
| `FS` | `4096` | Sampling frequency (Hz). |
| `WINDOW_PTS` | `200` | Number of samples per analysis window. |
| `SEED` | `42` | Random seed. |

To retrain the autoencoders, set `LOAD_PRETRAINED_MODELS = False`. Full-scale training is computationally expensive; GPU acceleration is recommended. Back up the supplied checkpoint before retraining because the training cell saves weights to `MODEL_PATH`.

## Selected results

The following values are taken from the saved outputs of the submitted notebook, not from the original publication or a newly executed benchmark.

### Synthetic signal evaluation (SNR = 22)

| Signal type | ROC AUC | TPR near 1% FPR |
| --- | ---: | ---: |
| BBH (known prior) | 1.000 | 0.999 |
| CCSN-like burst (unseen) | 0.999 | 0.979 |
| White-noise burst, 40–400 Hz (unseen) | 0.994 | 0.936 |

### Ablation study (synthetic CCSN-like burst, SNR = 20)

| Method | ROC AUC |
| --- | ---: |
| Full 12D GWAK | 0.999 |
| Correlation-only baseline | 1.000 |

The correlation-only baseline performs comparably to the full model under this simulated condition. This experiment does not establish an advantage of autoencoder features; further testing with realistic noise and weaker signals is needed.

### Real LIGO event evaluation

| Event | Minimum smoothed anomaly metric | Time relative to event GPS |
| --- | ---: | ---: |
| GW150914 | -0.61 | +0.007 s |
| GW190521 | +0.07 | +0.044 s |

More negative metric values indicate stronger signal-like responses. GW150914 crosses the illustrative zero reference, whereas GW190521 does not. These event-centered tests demonstrate the application of the pipeline to real strain data, but do not establish reliable blind-search detection or statistically significant event recovery.

## Limitations

- Synthetic waveforms, detector responses, and noise spectra are approximations; this is not an exact reproduction of the original GWAK training dataset or production pipeline.
- The synthetic ROC false-positive rate (FPR) is not equivalent to a time-based false-alarm rate (FAR) such as one event per year.
- The real-data tests use known event times and a limited O3a background calibration; they are not a full observing-run search.
- The checkpoint contains autoencoder weights; feature calibration and anomaly scoring are performed by the notebook.
- The Codabench helper exports NPY and CSV predictions; submission packaging and competition compliance have not been verified.

## AI, References and acknowledgments
- AI model:Gemini 3.5 Flash/ ChatGPT GPT-6.2. Primarily used for modifying code and organizing results.
- Raikman, R., et al. (2024). *GWAK: gravitational-wave anomalous knowledge with recurrent autoencoders*. Machine Learning: Science and Technology, 5(2), 025020. [DOI: 10.1088/2632-2153/ad3a31](https://doi.org/10.1088/2632-2153/ad3a31).
- Original GWAK implementation: [ML4GW/gwak](https://github.com/ML4GW/gwak).
- Public gravitational-wave data: [Gravitational Wave Open Science Center (GWOSC)](https://gwosc.org/).
- Gravitational-wave data processing: [GWpy](https://gwpy.github.io/).

This repository is an educational final project inspired by the original GWAK work and is not an official release of the LIGO Collaboration or ML4GW. The original authors are credited for the underlying methodology.
