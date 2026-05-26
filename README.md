# ProCapNet: Dissecting the *cis*-regulatory syntax of transcription initiation with deep learning

**Fork note ([ProCapNet-Meth](https://github.com/yuncongmao/ProCapNet-Meth)):** This branch extends upstream [kundajelab/ProCapNet](https://github.com/kundajelab/ProCapNet) with **MethylBPNet** — a sequence-to-methylation model (ProCapNet-style dilated CNN + binomial loss on bulk bisulfite counts). Original ProCapNet PRO-cap training and interpretation code is unchanged; methylation training lives alongside it under `src/2_train_models/`.

This repository contains all of the code used for data downloading and processing, model training, evaluation, and interpretation, and downstream analyses used in the ProCapNet paper (preprint: https://www.biorxiv.org/content/10.1101/2024.05.28.596138v2).

In this project, we trained a neural network to predict transcription initiation (measured by PRO-cap experiments) at base-resolution using the BPNet model framework. We then interpreted the model to discover initiation-predictive sequence motifs, characterize how the epistasis between these motifs regulates the rate and positioning of transcription initiation, investigate the sequence logic behind enhancer-RNA, and more.

---

### Quick-access Roadmap: Why Are You Here?

**0. I want to make a model prediction or get model importance / contribution scores for my favorite DNA sequence using ProCapNet.**

This repository is optimized for reproducing the work in the paper; you might be more interested in using the following stand-alone Colab notebook, which downloads ProCapNet already-trained models from the ENCODE portal and shows how to make predictions or generate scores: https://colab.research.google.com/drive/18H0cUVEksnDKV0STLuemrI1rW7YDj4Gw?usp=sharing 

**1. I want to download the same dataset(s) you used.**

See `src/0_download_files/0.1_download_data.sh` -- this script shows how most data files were downloaded from the ENCODE portal, including the PRO-cap experiments, DNase peaks, candidate cis-regulatory element annotations, and RAMPAGE experiments, in all cell types used in the paper. For the chromatin accessibility and histone modification datasets used in the cross-cell-type analysis, see `src/0_download_files/0.2_download_histone_marks.sh`. For ENCODE accession IDs for each experiment, see the Supplemental Table in the manuscript.

**2. I want to know how you processed the model training data.**

PRO-cap data itself was processed from BAMs to bigWigs using this script: `src/1_process_data/1.0_process_bams.sh`.

Model training used both PRO-cap peaks ("positive" examples) and DNase peaks not overlapping PRO-cap peaks ("negative" examples). These two sets of loci were processed using the scripts `src/1_process_data/1.1_process_peaks.sh` and `src/1_process_data/1.2_process_dnase_peaks.sh`, respectively. The second script relies on outputs from the first.

**3. I want to know the exact model architecture you used.**

See `src/2_train_models/BPNet_strand_merged_umap.py` for the model architecture and training loop. All model training and evaluation is implemented in PyTorch and largely adapted from Jacob Schreiber's `bpnet-lite` repository (https://github.com/jmschrei/bpnet-lite). If you are looking for any implementation of BPNet, rather than ProCapNet specifically, check out `bpnet-lite` instead. The ProCapNet implementation is modified from `bpnet-lite` in two main ways: 1) while the model makes two-stranded predictions, the loss functions are effectively applied jointly across the two strands; and 2) ProCapNet uses mappability-aware training, where the model is not penalized for mispredictions on bases that are not uniquely mappable by sequencing reads. See the Methods section of the paper for further details.

Model hyperparameters are stored in `2_train_models/hyperparams.py`.

**4. I want to see how final model predictions or importance scores / contribution scores / DeepSHAP scores / sequence attributions were generated.**

See the scripts in `src/3_eval_models`, particularly `src/3_eval_models/eval_utils.py`, for the former.

See the scripts in `src/4_interpret_models`, particularly the `get_attributions()` function in `src/4_interpret_models/deepshap_utils.py`, for the latter.

**5. I want to know how you identified motifs from contribution scores.**

Motif identification consists of two steps: 1) running TF-MoDISco, and 2) calling instances of the motif patterns found by TF-MoDISco.

We ran TF-MoDISco using tf-modiscolite, the sped-up and cleaned-up implementation by Jacob Schreiber (https://github.com/jmschrei/tfmodisco-lite, soon to be moved to the official TF-MoDISco repository). See the function `_run_modisco()` in the file `src/5_modisco/modiscolite_utils.py` for the parameters and inputs used.

Motif instance calling was performed using the following script: `src/6_call_motifs/call_motifs_script.py` Thresholds in that script were tuned manually to minimize false-positive and false-negative rates.

**6. I want to see how a specific model evaluation, analysis, or other result in the paper was produced.**

See `src/figure_notebooks/`. Each figure and table in the paper has an associated jupyter notebook (the analyses for some supplementary figures and tables are contained within the main figure's notebook). The notebooks contain all the code to go from the outputs of the folders numbered 1-6 in `src/` (model prediction, contribution scoring, motif calling) to the plots in the figures themselves.

**7. I want to train or interpret my own ProCapNet model on a dataset of my own; also, I am having trouble running the code as-is and want a streamlined version.**

See `src/standalone_scripts/`. All you need to do is change the filepaths at the top of the script to point to your data and desired results save paths.

**8. I want to re-run your entire workflow, as it was run for the manuscript.**

See below!

**9. I want to train or evaluate the MethylBPNet methylation model (this fork).**

See [MethylBPNet (Phase 1)](#methylbpnet-phase-1) below. Start with `smoke_test_methylation.py`, then full training via `train_methylation.py`, then held-out chr8 prediction via `predict_chr8.py`.

---

## MethylBPNet (Phase 1)

MethylBPNet predicts the probability of CpG methylation at callable CpG anchors from 2114 bp DNA sequence (ProCapNet-style architecture). Training uses methylated read counts `k` and total coverage `n` from BigWigs, with loss evaluated only at positions passing a coverage mask.

### New and modified files

| File | Role |
|------|------|
| `src/2_train_models/methylation_model.py` | Dilated CNN head (512 filters, 8 layers by default) |
| `src/2_train_models/methylation_data.py` | On-the-fly `k` / `n` / mask / sequence dataset |
| `src/2_train_models/methylation_config.py` | YAML config loader |
| `src/2_train_models/methylation_metrics.py` | Validation NLL + held-out accuracy metrics |
| `src/2_train_models/losses.py` | Adds `methylation_binomial_loss` (coverage-weighted BCE) |
| `src/2_train_models/train_methylation.py` | Training loop, early stopping, W&B, resume |
| `src/2_train_models/predict_chr8.py` | chr8 BigWig export + held-out metrics |
| `src/2_train_models/build_callable_anchors.py` | Build train/valid/test CpG anchor BEDs from mask |
| `src/2_train_models/smoke_test_methylation.py` | Micro/medium smoke tests before full training |
| `src/2_train_models/config/methylation_paths.yaml` | Full-run paths and hyperparameters |
| `src/2_train_models/config/methylation_fast.yaml` | Faster config for debugging |
| `src/2_train_models/config/smoke_subset.yaml` | Tiny smoke anchors |
| `src/2_train_models/config/smoke_medium.yaml` | Medium smoke anchors |

Cluster Slurm wrappers (optional, not in this repo by default) may live under `scripts/methylation/` or in a separate `meth_scripts` directory on Sherlock.

### Chromosome splits

| Split | Chromosomes | Use |
|-------|-------------|-----|
| Train | chr2–chr7, chr9–chr22 | Fit model |
| Validation (early stop) | chr1 | Tune / stop training |
| Test (report once) | chr8 | Held-out NLL, BigWig, accuracy metrics |

### Configure paths

Edit `src/2_train_models/config/methylation_paths.yaml` (or pass `--config`). Typical layout on Sherlock:

```
/scratch/ctc/<user>/meth/
├── methylation/
│   ├── bigwig/          # k and n BigWigs
│   ├── masks/           # e.g. loss_mask_cov10_strict.bw
│   └── anchors/         # train/valid/test_callable_cpg.bed.gz
├── reference/           # hg38.fa, hg38.chrom.sizes
└── results/
    ├── models/sparse_no_bg/     # model.pt, last.pt, metrics.tsv, config.yaml
    ├── metrics/sparse_no_bg/    # heldout_nll.tsv, chr8_prediction_metrics.tsv
    └── predictions/sparse_no_bg/  # chr8_prediction_probability.bw
```

Do not commit large data, checkpoints, or W&B logs to Git.

### Workflow

```bash
cd src/2_train_models
conda activate procapnet   # PyTorch 2.1+ with CUDA sm_90 for H100

# 1) Smoke test (required before full train if using --require-smoke-pass)
python smoke_test_methylation.py --config config/smoke_subset.yaml --build-anchors

# 2) Build full anchors (if not already built)
python build_callable_anchors.py --mask masks/loss_mask_cov10_strict.bw

# 3) Full training (GPU)
python train_methylation.py --config config/methylation_paths.yaml --wandb

# Resume after Slurm timeout:
python train_methylation.py --config config/methylation_paths.yaml --wandb \
  --resume-from /scratch/ctc/<user>/meth/results/models/sparse_no_bg/last.pt

# 4) chr8 prediction + metrics (GPU)
python predict_chr8.py \
  --checkpoint /scratch/ctc/<user>/meth/results/models/sparse_no_bg/model.pt
```

### Training outputs

Written under `results_dir` from config (default `results/models/sparse_no_bg/`):

- `model.pt` — best validation NLL checkpoint
- `last.pt` — latest epoch (for resume)
- `metrics.tsv` — per-epoch train loss and validation NLL
- `config.yaml` — frozen run config + `best_val_nll`

W&B project: `methylbpnet` (optional; set in config or env).

### Prediction / evaluation outputs

After `predict_chr8.py`:

| Output | Description |
|--------|-------------|
| `results/metrics/.../heldout_nll.tsv` | Coverage-weighted binomial NLL on chr8 (backward compatible) |
| `results/metrics/.../chr8_prediction_metrics.tsv` | NLL, Pearson/Spearman, MSE/MAE, Brier, accuracy@0.5, coverage-weighted variants |
| `results/predictions/.../chr8_prediction_probability.bw` | Per-CpG predicted methylation probability on chr8 |

Metrics are computed at all masked CpG positions with coverage &gt; 0 in the 1000 bp output window, not only at anchor centers.

### Upstream ProCapNet

To pull original ProCapNet updates:

```bash
git fetch upstream
git merge upstream/main   # or rebase your feature branch
```

---

## Running Everything From Scratch

The script `run_everything.sh` exists as a roadmap of what order to run all of the code in. I would probably not literally run this script, because that would take weeks on a good GPU; instead I would recommend running the commands inside it one-by-one.

### Installation & Setup

First, make a directory for everything to happen in, and move into that directory. Then download this repository and move inside it.

```
mkdir -p "/users/me/procapnet"
cd "/users/me/procapnet"
git clone http://git@github.com/kundajelab/ProCapNet.git
cd ProCapNEt
```

The script `setup_project_directory.sh` will build the directory structure for all the raw + processed data, all the models saved after training, and all model outputs.

You will also probably want to set up a conda environment or similar way of having all the correct Python packages. See `conda_env_spec_file.txt` for every package and version used to run everything.

### From Downloading Data to Calling Motifs

From here on out, every step consists of just running the script `runall.sh` inside of each of the folders in `src/` numbered 1 through 6.

For example, to populate your new data directory with data, and then process that data, you would run these scripts:
```
./src/0_download_files/0_runall.sh
./src/1_process_data/1_runall.sh
```
Note that in some cases, there are additional *optional* `runall.sh` scripts, which are for if you are looking to reproduce a specific, singular result far downstream of training models. For instance, `./src/1_process_data/1_runall.sh` processes all the data you need to train a model, get contribution scores and motifs, etc., while `./src/1_process_data/1_runall_optional_annotations.sh` will also process all the extra data needed to run the model evaluations stratified by various region classifications from Figure 1 of the paper. These optional scripts are also included in `run_everything.sh`, but you can skip running them if you don't need to produce the results that depend on them.

Note #2: model training, prediction, and contribution score generation are expecting to be run on a GPU, and the `runall.sh` scripts for those steps expect an input argument specifying the ID of the GPU to use. If you're not sure what GPU ID to use, 0 is a good guess. 

Note #3: trained models are saved using unique identifiers -- namely, timestamp strings. To point the model prediction and contribution score scripts at the correct models, you will need to supply the timestamps of the models you trained. So for example, in `src/3_eval_models/3_runall.sh`, you would edit this line:
```
timestamps=( "2023-05-29_15-51-40" "2023-05-29_15-58-41" "2023-05-29_15-59-09" "2023-05-30_01-40-06" "2023-05-29_23-21-23" "2023-05-29_23-23-45" "2023-05-29_23-24-11" )
```
### Re-Creating Plots, Figures, Tables, and Stats

Any jupyter notebook in `src/figure_notebooks/` can be run once you have run the scripts in folders 1-6. They require the same conda environment as the scripts -- the package `nb_conda_kernels` was used for running notebooks inside conda environments. The notebooks show plots inside the notebooks themselves, but also save every plot to the `figures/` folder in high resolution.

Note that you may need to point notebooks to the correct GPU and correct model timestamps in the same way as with earlier scripts, but in the case of the notebooks, you'll need to edit the info directly in the first few cells of each notebook.

That's it!

---

### Code credits:
- Jacob Schreiber (@jmschrei)'s bpnetlite, tf-modiscolite, and tangermeme repositories are the backbone of this repository
- Alex Tseng (@amtseng)'s code for model training and evaluation in PyTorch is incorporated into bpnet-lite
- Otherwise code is authored by Kelly Cochran (@kellycochran)
- MethylBPNet Phase 1 (`src/2_train_models/methylation_*.py`, `train_methylation.py`, `predict_chr8.py`, etc.) — Stanford CZI T-cell project fork maintained at [yuncongmao/ProCapNet-Meth](https://github.com/yuncongmao/ProCapNet-Meth)

### Repositories this project uses
- https://github.com/jmschrei/bpnet-lite
- https://github.com/jmschrei/tfmodisco-lite
- https://github.com/jmschrei/tangermeme


## Primary Dependencies
- Python ~ 3.9
- Pytorch (GPU version) v1.12 (py3.9_cuda11.6_cudnn8.3.2_0) — **MethylBPNet full training on H100 uses PyTorch 2.1+ with CUDA 12.1 (`sm_90`)**
- numpy v1.22
- pybigwig v0.3.18
- pyfaidx v0.7
- Captum v0.5 (for deepshap)
- modisco-lite v2.0.0
- bedtools v2.30
- scikit-learn v1.1.2
- scipy v1.10
- pandas v1.4.3
- h5py v3.7
- meme v5.4.1
- statsmodels v0.13.2
- logomaker v0.8
- matplotlib v3.5.2
- jupyter_core v4.10, IPython v 8.4, and nb_conda_kernels v2.3.1
- pyyaml, wandb (MethylBPNet training and logging)

## LICENSE

This project is covered under the MIT License.

Copyright (c) 2023 Kundaje Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
