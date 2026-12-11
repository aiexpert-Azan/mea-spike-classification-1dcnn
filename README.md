# Identifying a Patched Neuron's Spikes in a Real 256-Electrode MEA Recording (1D-CNN)

A reproducible pipeline that turns a raw multi-electrode recording from mouse retina into spike waveforms and uses a 1D convolutional neural network (PyTorch) to decide which detected spikes were fired by one specific, experimentally identified neuron.

> **Background:** A *microelectrode array (MEA)* records the electrical activity of neurons through many tiny electrodes. Each neuron fires brief (~1 ms) voltage pulses called *spikes*. *Spike sorting* means assigning each detected spike to the neuron that produced it.

**Kaggle notebook:** (https://www.kaggle.com/code/azanxh/notebook4fe9efc2ff?scriptVersionId=381151118)

## Data

Real recording from [Spampinato et al., 2018 (eLife), Zenodo 1205233](https://zenodo.org/records/1205233) (CC-BY 4.0), file `20160426_patch3`: mouse-retina ganglion cells on a 16x16 MEA (20 kHz), recorded simultaneously with a patch-clamp electrode on one cell. The patch electrode gives the exact firing times of that neuron, which serves as ground truth.

## Task

Among all spike-like events detected on the four electrodes closest to the patched cell, classify each event as:
- **class 1:** fired by the patched neuron (a ground-truth spike occurred within 1 ms)
- **class 0:** other neurons or noise

## Pipeline

```
Raw 256-channel recording (uint16, memory-mapped)
  -> Select the 4 electrodes nearest the cell (spike-triggered average)
  -> Band-pass filter 300-3000 Hz (zero-phase Butterworth)
  -> MAD noise estimate + threshold detection (-4.5 sigma, 3 ms dead time)
  -> 60-sample waveform windows on 4 channels
  -> Ground-truth labels from the patch-clamp spike times
  -> Chronological split: first 60% train / next 20% val / last 20% test
  -> 1D-CNN (3 conv blocks, BatchNorm, global average pooling)
  -> Evaluation vs a PCA + RBF-SVM baseline
```

## Results (held-out test set, last 20% of the recording, 639 events)

| Model | F1 (patched neuron) | Accuracy |
|---|---|---|
| PCA (10 comps) + RBF-SVM baseline | 0.995 | n/a |
| **1D-CNN** | **0.994** | **0.994** |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| other / noise | 0.997 | 0.990 | 0.993 |
| patched neuron | 0.991 | 0.997 | 0.994 |

The 1D-CNN matches the classical baseline; it does not outperform it. For this single-cell, high-SNR case, waveform shape is already well separated by classical features.

| Spike-triggered average | Detection on real signal |
|---|---|
| ![sta](results/01_spike_triggered_average.png) | ![det](results/02_real_signal_and_detection.png) |

| Waveforms by class | Training curves |
|---|---|
| ![wave](results/03_waveforms_by_class.png) | ![curves](results/04_training_curves.png) |

![cm](results/05_confusion_matrix.png)

## Run it

1. Open `spike_detection_real_mea_kaggle.ipynb` on Kaggle (GPU on, Internet on).
2. Run all cells. The recording (~1.3 GB) downloads automatically from Zenodo. Figures and `metrics.json` are saved to `results/`.

## Limitations

- Only events the threshold detector finds are classified; spikes missed by the detector are not recovered (detector recall is printed in the notebook).
- Only one neuron has ground truth, so this is a one-vs-rest task, not full multi-neuron sorting.
- Overlapping spikes closer than 3 ms are not separated.
- One recording; no cross-recording generalisation test yet.

## Next steps

Validate across other recordings in the dataset, handle overlapping spikes, test multi-neuron sorting with tools such as SpyKING CIRCUS or Kilosort via SpikeInterface, and compare detection recall against learned detectors.

## Tech

Python, NumPy, SciPy, PyTorch, scikit-learn, Matplotlib.

## Citation

Spampinato G. L. B. et al. (2018). Ground truth recordings for validation of spike sorting algorithms. Zenodo, doi:10.5281/zenodo.1205233.
