<div align="center">

# Measure-to-measure Regression with Transformers

[![Paper](https://img.shields.io/badge/paper-arxiv.2605.28075-B31B1B.svg)](https://arxiv.org/abs/2605.28075)
[![python](https://img.shields.io/badge/-Python_3.10-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch_2.6-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![lightning](https://img.shields.io/badge/-Lightning_1.9-792ee5?logo=pytorchlightning&logoColor=white)](https://lightning.ai/)
[![hydra](https://img.shields.io/badge/Config-Hydra_1.3-89b8cd)](https://hydra.cc/)
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](LICENSE)

<img src="assets/m2m_figure_animated.gif" width="85%"/>

</div>

## Description

This repository contains the code for [Measure-to-measure Regression with Transformers](https://arxiv.org/abs/2605.28075).

Measure-to-measure (M2M) regression learns a map between probability measures from observed pairs of input and output measures. We use transformers, whose attention acts on a set of particles as a mean-field interaction, in two ways:

- **Static M2M maps** send an input measure to an output measure in one forward pass. They are trained with a distributional loss: energy distance (M2M-ED), Sinkhorn $\mathcal{W}_1$ or $\mathcal{W}_2$ (M2M-$\mathcal{W}_1$, M2M-$\mathcal{W}_2$), MMD (M2M-MMD), or MSE between OT-paired particles (M2M-OTMSE).
- **Dynamic M2M maps (M2M-TFM)** learn a measure-dependent velocity field with flow matching. Predictions are obtained by integrating the ODE from the input measure.

The code covers the multi-measure object experiments (Sec 5.1) and the patient-derived organoid experiments (Sec 5.3). The McKean-Vlasov experiments (Sec 5.2) are contained in the mkv directory.

If you find this code useful in your research, please cite (expand for BibTeX):

<details>
<summary>
M. Vandergrift, M. White, Y. Polyanskiy, P. Rigollet, L. Atanackovic. Measure-to-measure Regression with Transformers, 2026.
</summary>

```bibtex
@article{vandergrift2026measure,
  title={Measure-to-measure Regression with Transformers},
  author={Vandergrift, Matthew and White, Martha and Polyanskiy, Yury and Rigollet, Philippe and Atanackovic, Lazar},
  journal={arXiv preprint arXiv:2605.28075},
  year={2026}
}
```

</details>

## Installation

Training and evaluation need a CUDA GPU; the models are placed on the GPU with `.cuda()`.

```bash
git clone https://github.com/Matthew-Vandergrift/m2m-transformers.git
cd m2m-transformers

conda create -n m2m python=3.10
conda activate m2m

# PyTorch for your CUDA version, e.g. CUDA 12.6
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Runs are logged to CSV and [Weights & Biases](https://wandb.ai) (`src/conf/logger/wandb.yaml`). Run `wandb login` once, or add `logger.wandb.offline=True` to keep the logs local. The letters models also log figures to W&B, so keep the W&B logger on (offline is fine) for those runs. They also save their figures to `figs/`.

Runs are written to `logs/` (set in `src/conf/log_dir/default.yaml`). To choose the folder of a run, pass `hydra.run.dir=...` for a single run or `hydra.sweep.dir=...` for a sweep, as in the commands below.

## Repository structure

```
train.py                  train a model, then test it (test: True in src/conf/train.yaml)
test.py                   re-run that test for a saved checkpoint
src/conf/                 Hydra configs; experiment/ has one file per method and dataset
src/datamodule/           letters and organoid datamodules
src/models/               Lightning modules; components/ has the transformer and MLP networks
run_pca_ot_pairing.py     organoid data: OT pairing of control and treated cells
run_eval_trellis.py       organoid evaluation, writes the per-run results for Section 5.3
notebooks/                organoid data preparation, letters evaluation, organoid tables and plots
util/                     evaluation metrics
mkv/                      McKean-Vlasov experiments (Section 5.2)
figs/                     figures saved during letters training
```

"trellis" is the name used in the code for the organoid dataset.

## Methods

| Paper | Section 5.1 experiment | Section 5.3 experiment | `run_eval_trellis.py --method` |
|---|---|---|---|
| CFM | `letters_fm` | `trellis_fm` | `fm` |
| Meta-FM | `letters_mfm` | `trellis_mfm` | `mfm` |
| M2M-ED | `letters_m2m_static model.loss=energy` | `trellis_m2m_static model.loss=energy` | `m2m-ed` |
| M2M-$\mathcal{W}_1$ | `letters_m2m_static model.loss=wass-1` | `trellis_m2m_static model.loss=wass-1` | `m2m-wass1` |
| M2M-$\mathcal{W}_2$ | `letters_m2m_static model.loss=wass-2` | | |
| M2M-MMD | `letters_m2m_static model.loss=mmd` | | |
| M2M-OTMSE | `letters_m2m_static model.loss=mse` | `trellis_m2m_static model.loss=mse` | `m2m-mse` |
| M2M-TFM | `letters_m2m_tfm` | `trellis_m2m_tfm` | `m2m-tfm` |

The experiment configs are in `src/conf/experiment/`. The WFM baseline in Section 5.1 was run with the code released by its authors and is not included here. The methods for Section 5.2 are in `mkv/`.

## Data

### Section 5.1: paired multi-measure objects

The letters data is generated on the fly by `src/datamodule/letters_dataloader.py` from the glyphs in `arial.ttf`, so there is nothing to download. The training measures are all letters except X and Y, each in 10 random rotations. `datamodule.letters_system` selects the process that maps targets to sources: `diffusion` or `kernel_interaction`.

### Section 5.2: McKean-Vlasov SDEs

See `mkv/`.

### Section 5.3: patient-derived organoids

The raw data is from [Ramos Zapatero et al., Cell 2023](https://www.cell.com/cell/pdf/S0092-8674(23)01220-5.pdf) and can be downloaded [here](https://data.mendeley.com/datasets/hc8gxwks3p/1). The processed data used in the paper is `m2m_tfm_trellis_data.zip` (4.5 GB, 7.2 GB unzipped) on [Hugging Face](https://huggingface.co/datasets/lazaratan/meta-flow-matching-organoid-data-preprocessed). The other zip there, `organoid_data_preprocessed.zip`, is the data released with Meta Flow Matching and is not used here.

Download it and unzip it into `data/` in the repository root:

```bash
curl -L -O https://huggingface.co/datasets/lazaratan/meta-flow-matching-organoid-data-preprocessed/resolve/main/m2m_tfm_trellis_data.zip
unzip m2m_tfm_trellis_data.zip
mv m2m_tfm_trellis_data data
```

To keep the data somewhere else, point `datamodule.data_dir` at the unzipped folder. Each held-out patient (`pdo21`, `pdo27`, `pdo75`) has its own split. For each split, training reads two files from the zip:

- `split_patient_test_{split}.pickle`: the patient split.
- `trellis_44d_filtered_OT_w_5PCs_paired_data_{split}_thresh_0.1.pkl`: the filtered, OT-paired training populations and the test populations of the held-out patient (`paired_samples: True` in all organoid experiments).

To build these files from the raw data instead:

1. `notebooks/trellis_data.ipynb` writes `split_patient_test_{split}.pickle` and the normalized marker data `trellis_patients_{split}_normalized.npy`.
2. `notebooks/trellis_filter_data_ed.ipynb` keeps the control/treated population pairs whose energy distance is at least 0.1, and writes `trellis_44d_ed_filtered_data_{split}_thresh_0.1.pkl`. The notebook has one section per patient and saves to `data/`.
3. `run_pca_ot_pairing.py` pairs control and treated cells with exact OT computed in a 5-component PCA space, and writes the paired file above for every split:

   ```bash
   python run_pca_ot_pairing.py --data-dir data
   ```

## Training

Train a model with an experiment config, and override any value from the command line:

```bash
python train.py experiment=letters_m2m_tfm
python train.py experiment=letters_m2m_static model.loss=energy
python train.py experiment=trellis_m2m_tfm datamodule.split=pdo27 datamodule.seed=1
```

Sweeps (`-m`) run on the local machine, one job at a time. To submit them to SLURM with submitit instead, add `launcher=hpc_cluster` and set your account and GPU type in `src/conf/launcher/hpc_cluster.yaml`.

## Evaluation and reproducibility

> **Note:** every training run ends with a test pass whose metrics are logged as `test/*` to W&B and CSV. These are a per-run check and are **not** the numbers reported in the paper. The results in the paper are computed as described for each section below: in `notebooks/letters_eval.ipynb` for Section 5.1, and with `run_eval_trellis.py` followed by `notebooks/trellis_plot_preds.ipynb` for Section 5.3. Both aggregate over seeds (and, in Section 5.3, over held-out patients).

To re-run the per-run test for a saved checkpoint:

```bash
python test.py experiment=trellis_m2m_tfm datamodule.split=pdo21 ckpt_path=/path/to/run/checkpoints/ ckpt=<checkpoint>.ckpt
```

For letters checkpoints, also pass `datamodule.batch_size=1 datamodule.shuffle=False`.

### Section 5.1: paired multi-measure objects

The results are Table 1 in the main text and Tables 19 and 20 in Appendix C.1. Train, then evaluate in `notebooks/letters_eval.ipynb`. As an example, the M2M-TFM row of Table 1:

1. Train five seeds for each process:

   ```bash
   python train.py -m experiment=letters_m2m_tfm \
       datamodule.letters_system=diffusion,kernel_interaction \
       datamodule.seed=1,2,3,4,5 \
       hydra.sweep.dir=logs/letters/letters_m2m_tfm
   ```

2. In `notebooks/letters_eval.ipynb` (`base_path` points to `../logs/letters/`), run the setup cells, then the M2M-TFM cell. For every run it loads `checkpoints/last.ckpt`, generates eight held-out objects (X, Y, 5, 8, triangle, heart, Y+7 and 2+circle) with 2,000 particles each under that run's process, integrates the learned flow, and computes $\mathcal{W}_1$, $\mathcal{W}_2$, MMD and ED.

3. Run the cell that builds the merged table with the global average. Scores are averaged over the objects of each run, then the mean and standard deviation are taken over seeds. The `AVERAGE` group is Table 1, and the "LaTeX table (global average only)" cell prints it. The per-group rows (left-out letters, numbers, shapes, composites) are Table 19 for diffusion and Table 20 for kernel interactions.

The other rows work the same way with the experiments from the [Methods](#methods) table. All static maps go in one folder (`logs/letters/letters_m2m_static`, sweeping `model.loss=energy,mmd,wass-1,wass-2,mse`). The notebook labels the methods FM (CFM), MFM (Meta-FM), M2M-FM (M2M-TFM) and M2M-Map (loss) for the static maps, and renames them in the LaTeX cells. The WFM rows are read from saved predictions of the original WFM code; set `npz_directory` in the WFM cell to where they are.

### Section 5.2: McKean-Vlasov SDEs

See `mkv/`.

### Section 5.3: patient-specific treatment response

The results are Table 3. Train, evaluate each run with `run_eval_trellis.py`, then build the table in `notebooks/trellis_plot_preds.ipynb`. As an example, the M2M-TFM row of Table 3:

1. Train four seeds for each held-out patient:

   ```bash
   python train.py -m experiment=trellis_m2m_tfm \
       datamodule.split=pdo21,pdo27,pdo75 \
       datamodule.seed=1,2,3,4 \
       hydra.sweep.dir=logs/trellis/trellis_m2m_tfm
   ```

   Each run keeps the checkpoint with the lowest validation $\mathcal{W}_1$, computed on held-out population pairs from the training patients.

2. Evaluate every run:

   ```bash
   python run_eval_trellis.py --method m2m-tfm \
       --runs-dir logs/trellis/trellis_m2m_tfm \
       --out-dir logs/trellis_eval
   ```

   For every run it loads the best checkpoint with its EMA weights, predicts each treated population of the held-out patient with 100 Euler steps, and averages the metrics over populations. Each run adds one row to `logs/trellis_eval/global_results_m2m-tfm_v4.csv`, and its predictions are saved as a pickle for the plots. For `m2m-tfm`, only runs with `num_heads=8` (the configuration in the paper) are evaluated. If the data is not where the runs were trained, add `--data-dir`.

3. In `notebooks/trellis_plot_preds.ipynb` (`base_dir` points to `../logs/trellis_eval/`), run the table cell. The mean and standard deviation over the 12 runs (3 patients × 4 seeds) give the row: $\mathcal{W}_1$ is `1-Wasserstein`, ED is `Energy-distance` and $r^2$ is `r2_pwf_corr`. The next cell prints the LaTeX table, and the last cell gives one table per patient.

The other rows use the experiments and `--method` names from the [Methods](#methods) table.

## Acknowledgements

This code builds on [Meta Flow Matching](https://github.com/lazaratan/meta-flow-matching) and the [Lightning-Hydra template](https://github.com/ashleve/lightning-hydra-template).

## License

This project is released under the [MIT License](LICENSE).
