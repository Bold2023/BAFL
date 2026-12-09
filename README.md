# BAFL: Band-Adaptive Fusion Learning for Invasive Neural Decoding via Local Field Potentials (AAAI 2027)

**Authors:** Yitao Qin\*, Liyuan Han\*, Xinrui Yang, Tielin Zhang†  
*\*Equal contribution. †Corresponding author.*

**Supplementary Material / Appendix:** [Appendix.pdf](./Appendix.pdf)

Official implementation of **BAFL** (AAAI 2027) for invasive local field potential (LFP) decoding across motor regression, emotion classification, visual classification, and recognition classification, together with Lynxi HE200 edge-deployment utilities.

Data, trained checkpoints, generated figures, logs, compiled binaries, and machine-specific paths are intentionally excluded.

## Repository layout

```text
BAFL/
|-- Appendix.pdf                  # Supplementary material and extended analyses (Appendices A--H)
|-- bafl/                         # BAFL model and shared preprocessing utilities
|-- tasks/
|   |-- motor/                    # preprocessing, BAFL training, and evaluation
|   |-- emotion/
|   |-- visual/
|   `-- recognition/
|-- deployment/                   # conversion, compilation, latency, and power
|-- configs/                      # paper hyperparameters, seeds, and split counts
`-- tools/                        # BAFL parameter counting
```

Run commands from the repository root so package imports and relative paths
resolve consistently. Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

The exact eight paper seeds (`42--49`) and BAFL hyperparameters (using task-learned static global band fusion, i.e., `use_dynamic_gate: false`) are recorded in
`configs/paper_settings.yaml`; trial-level split counts are in
`configs/dataset_splits.yaml`. These configuration files, rather than parser
defaults or exploratory settings, define the reported runs.

## Public datasets

All experiments use publicly available invasive field-potential datasets (see Appendix B and Appendix H in [Appendix.pdf](./Appendix.pdf) for details):

- **Motor:** Flint et al. (2012), 96-channel macaque motor cortex LFP dataset for 2-D hand-velocity regression.
- **Emotion:** Chao et al. (2015), 128-channel macaque ECoG/LFP recordings during fearful vs. neutral movie viewing (Monkey C / Chibi and Monkey K / Kin2).
- **Visual:** Allen Institute Visual Behavior Neuropixels dataset (Mouse 1 and Mouse 2, eight-class natural-image identification).
- **Recognition:** Keles et al. (2024), human multimodal movie-watching dataset (familiar vs. novel recognition across sessions).

## Preprocessing

The examples below use repository-relative placeholders.

```bash
# Motor: six-band, non-overlapping 100-ms examples
python -m tasks.motor.preprocess --raw_dir data/motor/raw --output_dir data/motor/processed --harmonic_decomp --segment_length 100 --d_lfp 96

# Emotion: raw and six-band trial examples
python -m tasks.emotion.preprocess --movie_dir data/emotion/raw --output_dir data/emotion/processed --n_channels 128

# Visual: repeat once per NWB recording
python -m tasks.visual.preprocess --session_nwb data/visual/session.nwb --lfp_nwb data/visual/lfp.nwb --session_name 20201007_probeA --output_dir data/visual/processed --n_channels 90

# Recognition: variable-length raw and six-band trial files
python -m tasks.recognition.preprocess --nwb_dir data/recognition/raw --output_dir data/recognition/processed --series_key LFP_macro --n_channels 80
```

## BAFL training and evaluation

Paper experiments use seeds `42--49` and task-learned static global fusion weights (default, without `--use_dynamic_gate`). The following examples show seed 42.

```bash
# Motor
python -m tasks.motor.train_bafl --train_dir data/motor/processed/e2/e2_1 --test_dir data/motor/processed/e2/e2_2 --n_channels 96 --n_bands 6 --hidden_dim 16 --num_blocks_per_band 1 --dropout 0.4 --batch_size 64 --epochs 100 --lr 1e-3 --weight_decay 1e-3 --label_mean_timestep --seed 42 --checkpoint_dir checkpoints/motor/e2
python -m tasks.motor.evaluate --checkpoint checkpoints/motor/e2/MODEL.pt --test_dir data/motor/processed/e2/e2_2

# Emotion
python -m tasks.emotion.train_bafl --data_dir data/emotion/processed --representation harmonic --train_days TRAIN_DAY_1 TRAIN_DAY_2 --test_day TEST_DAY --task emotion2 --stage emotion --hidden_dim 32 --num_blocks_per_band 1 --dropout 0.4 --batch_size 32 --epochs 50 --lr 5e-3 --weight_decay 1e-3 --seed 42 --checkpoint_dir checkpoints/emotion

# Visual (Mouse 1 example)
python -m tasks.visual.train_bafl --data_dir data/visual/processed --representation harmonic --train_sessions 20201007_probeA --hidden_dim 64 --num_blocks_per_band 1 --dropout 0.2 --batch_size 8 --epochs 90 --lr 5e-4 --weight_decay 1e-3 --label_smoothing 0.01 --seed 42 --checkpoint_dir checkpoints/visual/mouse1
python -m tasks.visual.evaluate --data_dir data/visual/processed --representation harmonic --test_sessions 20201007_probeA --checkpoint checkpoints/visual/mouse1/MODEL.pt

# Recognition (Human 1; Human 2 uses four samples per trial)
python -m tasks.recognition.train_bafl --data_dir data/recognition/processed --representation harmonic --train_subjects sub-CS51 --train_sessions sub-CS51_ses-P51CSR2 --val_sessions sub-CS51_ses-P51CSR1 --alignment full_trial --segment_seconds 1.0 --stride_seconds 0.5 --train_mode random --samples_per_trial 2 --vote_method mean_prob --hidden_dim 16 --num_blocks_per_band 1 --dropout 0.6 --batch_size 16 --epochs 100 --lr 3e-4 --weight_decay 1e-3 --seed 42 --checkpoint_dir checkpoints/recognition/human1
python -m tasks.recognition.evaluate --checkpoint checkpoints/recognition/human1/MODEL.pt --data_dir data/recognition/processed --test_subjects sub-CS51
```

The independent-encoder ablation instantiates one complete encoder and channel
pool per frequency band. Recompute parameter counts with:

```bash
python tools/count_parameters.py
```

## Deployment

The deployment network preserves the compiler-compatible operator graph used
for hardware measurements. It remains separate from the training model because
the vendor compiler requires a restricted operator form.

```bash
# Convert a training checkpoint
python -m deployment.convert_checkpoint --task motor --checkpoint checkpoints/motor/model.pt --output deployment_models/motor.pth

# Compile with the vendor Lyngor SDK
python -m deployment.compile_lynxi --task motor --model deployment_models/motor.pth --output-dir compiled/motor

# Benchmark normalized x shaped [N, bands, time, channels]
python -m deployment.benchmark --backend gpu --model deployment_models/motor.pth --input deployment_inputs/motor.npz --output-dir results/motor_gpu
python -m deployment.benchmark --backend lynxi --model compiled/motor/Net_0 --input deployment_inputs/motor.npz --output-dir results/motor_lynxi

# Measure idle-subtracted power during sustained inference
python -m deployment.power --backend gpu --model deployment_models/motor.pth --input deployment_inputs/motor.npz --output-dir results/motor_gpu_power
```

Latency summaries report the median, Q1/Q3, and P5/P95. Raw latency and power
samples are retained by the commands so the supplementary deployment figure can
be regenerated.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{qin2027bafl,
  title={BAFL: Band-Adaptive Fusion Learning for Invasive Neural Decoding via Local Field Potentials},
  author={Qin, Yitao and Han, Liyuan and Yang, Xinrui and Zhang, Tielin},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```
