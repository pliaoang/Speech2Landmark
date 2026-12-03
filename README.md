# A Study on Lip Video Generation Driven by Speech Signals and Text

> **Course:** Senior Project I & II (U3094 / U3211), National Taipei University, Sep 2022 – Jun 2023  |  Team of 4  |  Speech and Multimedia Signal Processing Lab, advised by Prof. Chen-Yu Chiang

This project generates lip animation from speech. Audio is converted to log-mel features and a fully-connected network predicts, frame by frame at 60 fps, the (x, y) positions of **40 lip landmarks** extracted with MediaPipe FaceMesh. Combined with the lab's Mandarin TTS toolkit (SLMTK), the same model turns **text → speech → lip video**. About five minutes of recordings are enough to build a speaker's model.

![Predicted lip landmarks driven by speech](docs/figures/predicted_landmarks.gif)

## Overview

SLMTK builds personalized synthetic voices for patients who are losing their ability to speak (e.g. ALS). This project adds the visual channel: given audio — recorded or synthesized by SLMTK — it produces a matching mouth animation.

Two ways to use the system:

1. **Speech → lip video:** a recording goes through the model; predicted landmarks are rendered and muxed with the audio.
2. **Text → lip video:** text is synthesized to speech by SLMTK first, then follows the same path.

![SLMTK pipeline](docs/figures/slmtk_pipeline.png)

## Method

```mermaid
flowchart LR
    V[Video 60 fps] --> A[Extract audio]
    A --> M[16 kHz, pre-emphasis<br/>window 534, hop 267<br/>40 log-mel bands]
    V --> L[MediaPipe FaceMesh<br/>468 points → 40 lip points]
    L --> C[Centre on mouth<br/>MaxAbs scaling]
    M --> Z[z-score]
    Z --> N[MLP 40 → 1024 → 1024 → 80<br/>sigmoid + dropout]
    C -. target .-> N
    N --> R[Render points → video<br/>+ audio]
```

- **Data.** DS-1: 115 Mandarin words covering common mouth shapes (≈ 5 min, 16,496 frames). DS-2: sentences from the NTPU Voicebank corpus covering common initial/final combinations (≈ 16 min, 59,991 frames). Both were recorded by the same speaker.
- **Audio–video alignment.** Audio is resampled to 16 kHz, pre-emphasized, and analysed with a 534-sample window (33.75 ms) and a 267-sample hop, giving 60 feature frames per second — one per video frame. 40 mel bands, log, z-score.
- **Targets.** 40 of FaceMesh's 468 points describe the lips (80 values). Each frame is translated so the midpoint of the two mouth corners is the origin (removing head motion), then MaxAbs-scaled to [-1, 1].
- **Model.** Two hidden layers of 1024 units with sigmoid activations and dropout (1.2 M parameters), MSE loss, Adam (lr 1e-3), batch size 512, 8 : 1 : 1 split, PyTorch Lightning 1.9.5.

## Results

### Hyper-parameter study (DS-1, test MSE on normalized landmarks)

| Factor | Setting → test MSE |
|---|---|
| Batch size | 128: 0.003684 · 256: 0.002757 · **512: 0.002252** · 1024: 0.002152 · 2048: 0.001779 · 4096: 0.001717 |
| Learning rate | **1e-3: 0.002492** · 1e-4: 0.005939 · 1e-5: 0.010270 |
| Hidden units | 128: 0.005789 · 256: 0.004957 · 512: 0.004691 · **1024: 0.004474** · 2048: 0.003521 · 4096: 0.004493 |
| Dropout | 0.05: 0.002473 · **0.1: 0.002470** · 0.2: 0.002564 · 0.3: 0.002719 · 0.4: 0.003420 · 0.5: 0.002673 |
| Epochs | 10: 0.011150 · 100: 0.009903 · 1000: 0.004778 · 4000: 0.002615 |

Bold = chosen setting. Larger batches reach lower loss for the same number of updates but need more epochs; 1024 hidden units over-fit after ~500 epochs, which dropout 0.1 fixes.

![Validation loss: batch size, learning rate, hidden units, dropout](docs/figures/hparam_sweeps.png)

### Lower test loss ≠ better video

For the word “他” (silence → speech → silence, so the mouth should go closed → open → closed), the 4000-epoch model has the lowest test loss but its mouth shakes between frames, while the 5-epoch model is smooth:

![Ground truth vs. 5 and 4000 epochs](docs/figures/epochs_strips.png)

Mean squared change of the landmarks between consecutive frames:

| | Ground truth | 5 epochs | 4000 epochs |
|---|---|---|---|
| Frame-to-frame MSE | 1.423 | 0.692 | 4.737 |

With so little data, long training over-fits: the model maps each sound to one memorized mouth shape instead of moving smoothly.

### Generalization

| Test data | Test MSE |
|---|---|
| DS-1 test split | 0.002615 |
| DS-2 sentence, same speaker | 0.063622 |
| DS-2 sentence, three other speakers | 0.052326 / 0.077894 / 0.097625 |

Loss rises on unseen material, yet videos from different speakers look similar — the mel features appear to discard most speaker timbre and keep the articulation.

### Word-level vs. sentence-level recordings

Models trained on sentence recordings barely open or close the mouth. Recording word by word gives clearly better videos:

![Predictions for “他” from four training sets](docs/figures/word_vs_sentence.png)

The lip-distance histograms explain why: word recordings contain many fully closed frames (between words), while in sentences the most common state is a slightly open mouth, so the model learns to output it for everything.

![Distribution of upper–lower lip distance](docs/figures/mouth_histograms.png)

Removing silent segments lowers the test MSE (DS-1 word: 0.0030 → 0.0016; DS-2 word: 0.0028 → 0.0020) but the model then never sees a closed mouth, so silent frames must be recorded with the mouth fully closed instead.

## Usage

```bash
pip install -r requirements.txt
```

**Inference** with the bundled scalers and a checkpoint from `expt_epoch/`:

```bash
python -c "import os; [os.makedirs(f'predict/{d}', exist_ok=True) for d in ['video','audio','mel','landmark','landmark_hat','frame','frame_hat','video_no_snd','video_no_snd_hat','video_with_snd','video_with_snd_hat']]"
# put .wav files in predict/audio, then
python predict.py          # output: predict/video_with_snd_hat/*.mp4
```

Edit `ckpt_path` in `predict.py` to choose another checkpoint.

**Training** on the bundled, normalized DS-1 features:

```bash
python main.py --expt 1 --epochs 1000 --batch_size 512 --n_hidden 1024 --d_rate 0.1 --lr 1e-3
tensorboard --logdir .
```

**Preprocessing new recordings:** set the folder paths at the bottom of `prepro.py` and run it; it writes `norm_mel.npy`, `norm_landmark.npy` and the two scalers.

## Project Structure

```
prepro.py              video → audio → log-mel; video → lip landmarks; normalization
main.py                dataset, MLP, training / validation / test (PyTorch Lightning)
predict.py             audio → landmarks → rendered video with sound
norm_mel.npy           DS-1 features (16,496 × 40)
norm_landmark.npy      DS-1 targets  (16,496 × 80)
scaler_mel.pkl, scaler_landmark.pkl
expt_epoch/            checkpoints and TensorBoard logs of the epoch study
jitter_test/           landmark sequences used for the frame-to-frame analysis
docs/figures/          figures from the project report
```
