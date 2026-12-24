# Déjà VAE: When Do Autoencoder Traces Reveal Generated Images?

Code, per-image scores and benchmark-matching lists for the paper of the same title (Saugat Pandey, [arXiv:2611.31036](https://arxiv.org/abs/2611.31036), 2026).

A latent diffusion model's output has already passed through the model's autoencoder, so encoding and decoding it again
changes it very little. This repository measures when that "déjà vu" reveals a generated image: where it is visible inside a
frozen foundation model, which decoder it belongs to, and what removes it. The paper also includes a size-matched version of
Chameleon and two size-matched evaluations of Synthbuster (real photographs downscaled or cropped to each generated image's size).

The repository contains **no dataset images**, apart from the two 256-pixel crops shown in Figure 1 and their autoencoder copies (`code/figures/fig1_assets/`). The datasets are available from their authors (see "Data").

## Quick check (one minute, no GPU, no images)

```bash
cd code
pip install numpy pandas
python reproduce_main_table.py ../data/scores
```

This recomputes every cell of Table 2 (TPR at 5% and 1% FPR, worst generator, and false-positive rate on degraded reals,
for GenImage, Chameleon and Synthbuster) and of Table 3 (Synthbuster with downscaled and with cropped reals) from the
released per-image scores.

## Contents

```
README.md
LICENSE                       MIT
data/
  scores/<benchmark>.csv.gz   per-image scores of every method and seed (see "Score files" below)
  scores/aeroblade_*.csv.gz   AEROBLADE LPIPS distances on the fixed stratified subsets
  matching/                   lists that rebuild size-matched Chameleon, its control and the Synthbuster split
  decoder_bank_synthbuster_prespecified.txt   Table 1 (top) as produced before the post-hoc SDXL analysis
  decoder_bank_synthbuster_with_posthoc.txt   the same report including the post-hoc SDXL 1.0 column
  decoder_bank_synthbuster_cropped.txt        Table 1 (bottom): the bank with cropped reals
code/
  requirements.txt
  reproduce_main_table.py     Tables 1 and 2 from data/scores
  *.py                        experiments (see "Paper to code")
  pipelines/*.sh              the order in which the experiments were run
  figures/*.py                every figure in the paper
```

## Score files

One row per evaluation image (calibration and test splits). Columns:

- `image`: path relative to the dataset's root, as distributed by the dataset's authors. Prefixes:
  - `genimage/`
  - `chameleon_data/`
  - `synthbuster/synthbuster/` for Synthbuster's generated images
  - `synthbuster_real_matched/<generator>/<raise_id>.png` for RAISE-1k photographs downscaled to that generator's geometry
  - `synthbuster_real_cropped/<generator>/<raise_id>.png` for native-resolution crops of the same photographs (no resampling)
  - `cham_matched/` and `cham_ctrl/` for our transformed Chameleon fakes
- `split`: `calib` or `test`.
- `label`: 1 for generated, 0 for real.
- `source`: the generator.
- `<method>@seed<k>`: the score; higher means more likely generated. `<method>@seed<k>|degraded` is the score of the
  degraded copy of the same image, which is only used for test reals.

Deterministic methods have a single seed column (RIGID, Déjà VAE-TF). The released SimLBR head is one fixed model, so its
three seed columns are identical. Methods ending in `_SD1decoder` are the retrained detectors of Section 5 (Table 7);
methods ending in `_finallayer` read the final-layer class token instead of layers 8-18 (Sec. 7.1, App. E, Table 5).
`synthbuster_crop_matched.csv.gz` has the same generated images as `synthbuster_geometry_matched.csv.gz`, with cropped reals.
`aeroblade_synthbuster_no_resave.csv.gz` scores the same subset rows as stored, without the JPEG q95 re-save.
Fusions are not stored; they are the sum of two scores, each standardised on the calibration reals
(`reproduce_main_table.py` shows how).

| Column prefix | Paper name |
|---|---|
| `SimLBR_released`, `SimLBR_retrained` | SimLBR (released / retrained) |
| `supervised_probe`, `reconstruction_probe` | Supervised probe, Reconstruction probe |
| `RIGID_dinov2_pixel`, `RIGID_dinov2_norm`, `RIGID_dinov3` | RIGID variants |
| `DejaVAE_I`, `DejaVAE_P`, `DejaVAE_TF` | Déjà VAE-I, -P, -TF |
| `DejaVAE_P_noCF`, `DejaVAE_I_noCF` | Déjà VAE-P / -I trained without counterfactual reals |

## Data

Download the datasets from their authors:
- GenImage (Zhu et al., 2023)
- Chameleon (Yan et al., 2025)
- Synthbuster (Bammey, 2024; Zenodo 10.5281/zenodo.10066460; `code/pipelines/dl_synthbuster.sh` checks the MD5)
- RAISE-1k (Dang-Nguyen et al., 2015; `code/raise_download.py` takes the CSV the RAISE site provides after registration)

The scripts expect the data under `~/anchor_data/` and write intermediate results to `runs/` next to the code. The
dataset paths are set at the top of `prepare_genimage.py`, `cham_match.py` and `synthbuster_prep.py`. Model weights are
loaded by name from public Hugging Face repositories (Appendix A).

Rebuilding the benchmark variants:
- **Synthbuster with downscaled reals:** `synthbuster_prep.py make <RAISE_DIR>`. The split by RAISE id is listed in
  `data/matching/synthbuster_raise_split.csv`, and the excluded photograph in `synthbuster_excluded.txt`.
- **Synthbuster with cropped reals:** `synthbuster_crop.py make <RAISE_TIFF_DIR>` (after the step above; same ids and split).
- **Size-matched Chameleon and its control:** `cham_match.py make` and `cham_match.py make_ctrl` (seed 17). The resulting
  image sizes are listed in `data/matching/` for checking.

## Paper to code

| Paper | Code | Pipeline |
|---|---|---|
| Sec. 3: training rows, Déjà VAE heads, evaluation | `dejavae.py`, `anchor_pilot.py` | `run_dv2.sh` |
| Sec. 3: baselines (SimLBR, probes) | `anchor_pilot.py` | `run_p2.sh`, `run_p3.sh`, `run_p4.sh`, `run_chameleon.sh` |
| Sec. 3: RIGID, AEROBLADE | `rigid.py`, `aeroblade.py` | `run_baselines.sh`, `run_e3.sh`, `run_rigid_norm.sh` |
| Sec. 3: layer pilot; Synthbuster matchings (downscaled, cropped) | `dv_layers.py`, `synthbuster_prep.py`, `synthbuster_crop.py` | `run_e5.sh`, `run_review.sh` |
| Sec. 4: layer curves, copy conditions (Fig. 2); CLIP layer curve | `dv_layers_full.py`, `dv_layers_clip.py` | `run_e1e2e4.sh`, `run_after_e5b.sh` |
| Sec. 5: Synthbuster decoder bank (Table 1), post-hoc SDXL analysis, cropped reals | `dv_bank_sb.py`, `dv_bank_sdxl.py`, `dv_bank_sb_crop.py` | `run_e5b.sh`, `run_e5b_resume.sh`, `run_review2.sh` |
| Sec. 5: exact decoder vs best other autoencoder (AUROC margins) | `review_bank_margin.py` | `run_review_cpu.sh` |
| Sec. 5, App. G: GenImage and Chameleon bank (Figs. 6, 7), BigGAN resolution control | `dv_bank_full.py`, `dv_bank_q95.py`, `dv_bank_res.py`, `review_cpu2.py` | `run_e1e2e4.sh`, `run_review.sh` |
| Sec. 5, App. H: copies from SD1's decoder (Table 7) | `dejavae.py` (`DV_AE=...`), `e8_compare.py` | `run_after_e5b.sh` |
| Sec. 6: main results (Table 2) | `dejavae.py report`, `reproduce_main_table.py` | `run_dv2.sh` |
| Sec. 7: Synthbuster comparison (Fig. 3, Table 3, App. F), photograph-level intervals, downscale factor | `sb_extra.py`, `sb_cluster.py`, `review_downscale.py`, `aeroblade.py --set sb_raw` | `run_e5.sh`, `run_review.sh`, `run_review_cpu.sh` |
| Sec. 7.1: final-layer head on both matchings; at equal FPR | `review_layer_sb.py`, `sb_crop_prefill.py`, `review_sb_testthr.py` | `run_review3.sh`, `run_review_cpu.sh` |
| Sec. 8: processing (Fig. 4), processing-aware training, blurred generated images | `dv_resize.py`, `dejavae.py` (`DV_AUG=post`), `dv_evasion.py` | `run_dv3.sh`, `run_review.sh` |
| Sec. 9, App. J: Chameleon audit (Fig. 5) and decomposition (Fig. 9) | `cham_match.py`, `e6_decomp.py` | `run_e6.sh`, `run_e6c.sh` |
| Sec. 10, App. K: fusion (Fig. 10) | `figures/fig_fusion.py` | |
| App. E: layer and counterfactual ablations (Table 5), pilot exclusion, linear vs MLP heads, final-layer heads under processing and blur, detectors scored on autoencoder copies | `review_cpu.py`, `review_cpu2.py`, `review_linear.py`, `review_copies.py`, `dv_resize.py`, `dv_evasion.py` (with `DV_WORK=runs/dv DV_FEAT=cls24`) | `run_review.sh`, `run_review3.sh`, `run_review_cpu.sh` |
| App. I: training-data scale (Fig. 8) | `scale_report.py` | `run_scale.sh` |
| App. A, Limitations: test-time cost per image | `latency.py` (`latency.py aero 4` for AEROBLADE) | `run_review2.sh` |

Internal names in the code: `dv-single` = Déjà VAE-I, `dv` = Déjà VAE-P, `dv-tf` = Déjà VAE-TF, `lbr_exact` = SimLBR
retrained, `simlbr_official` = SimLBR released, `sup` = supervised probe, `recon` = reconstruction probe. The files
`anchor_pilot.py` and `dv_bank.py` also contain code from an earlier pilot that the paper does not use.

## Revision (2026): released detectors, matched benchmarks and phone photographs

The revised paper adds a re-evaluation of five released detectors (B-Free, DDA, NPR, AlignedForensics, SPAI) on the same
images of every benchmark version, a metadata-only audit, size-matched GenImage, EvalGEN with matched real photographs,
and false-alarm tests on real phone photographs (VISION, and photographs from 2023-2026 phones on Wikimedia Commons).
Released detectors are run with their authors' code and weights,
outside this repository; `e1_score.py` lists the versions and the two memory-driven deviations.

| What | Code | Pipeline | Output in `data/` |
|---|---|---|---|
| Metadata audit (no pixels), files as stored and as scored (after the JPEG q95 re-save, suffix `_after_q95_resave`) | `benchmark_audit.py`, `figures/fig_audit.py` | | `results/metadata_audit.txt` |
| Metadata audit of any benchmark: a CSV manifest with columns `path` and `label` (0 real, 1 generated); `--resave` adds the q95 re-save | `benchmark_audit.py --manifest FILE.csv [--resave]` | | printed |
| Reproduction checks against published numbers (DDA's and SPAI's papers) | `repro_check.py`, `npr_variant_check.py`, `e1_score.py --sets eg_raw_fake` | | `results/reproduction_checks.txt`, `scores/reproduction_checks.csv.gz` |
| Size-matched GenImage and its processing-only control | `gi_match.py` (`make`) | `revision_gi.sh` | `matching/genimage_size_matched.csv` |
| Extended tables cited by the TIFS supplement (R1 paired changes, R2 order changes, R3 sharing effects, R4 GenImage-threshold false alarms) | `paper/supplement/make_tables.py` (manuscript repository) | | `results/extended_tables.md` |
| Symmetric GenImage control (both classes resized to 224 x 224) | `gi_match.py` (`sym`) | `revision_gi_s.sh` | `matching/genimage_symmetric.csv`, `scores/e1_genimage_symmetric.csv.gz` |
| EvalGEN with RAISE reals (downscaled, cropped to 1024 px) | `evalgen_prep.py` | `revision_eg.sh` | `matching/evalgen_reals.csv` |
| Released detectors and our methods on every version | `e1_score.py`, `e1_report.py`, `e1_stats.py`, `figures/fig_e1_slope.py` | `revision_eg.sh`, `revision_gi.sh` | `scores/e1_<version>.csv.gz`, `results/e1_*.txt`, `results/stats_*.csv` |
| Pre-registered test with SD1-decoder copies | `review_copies.py --ae sd1`, `zhou_compare.py` | `revision_e4.sh`, `revision_e4b.sh` | `results/zhou_compare.txt` |
| False alarms on VISION phone photographs | `e5_prep.py`, `e5_report.py`, `figures/fig_e5.py` | `vision_download.sh`, `revision_e5_vision.sh` | `scores/e5_vision.csv.gz`, `results/e5_vision_*` |
| False alarms on photographs from 2023-2026 phones (Wikimedia Commons), with post hoc checks for cropping, compression and size | `e6_commons.py`, `e6_report.py`, `e6_checks.py` | `revision_e6_recent_phones.sh` | `matching/e6_commons_selection*`, `scores/e6_recent_phones.csv.gz`, `results/e6_recent_phones_*` |
| Graphical abstract and figures of the Image and Vision Computing version (`FIG_IVC=1` renames the probe AEP) | `figures/fig_graphical_abstract.py`, `figures/style.py` | | |

`e1_export.py data` regenerates the revision's score files. In `scores/e1_*.csv.gz` and `scores/e5_vision.csv.gz` the
released detectors' columns (`bfree`, `dda`, `npr`, `alignedforensics`, `spai`) are the logits their code outputs; the
VISION file adds `device` and `scene` (the version-independent scene id used for paired comparisons). VISION
(Shullani et al., 2017; CC BY-SA 4.0) is downloaded from its authors' server with `vision_download.sh` and the list in
`data/matching/vision_subset.txt`. EvalGEN is distributed by the DDA authors (Chen et al., 2025).

The recent-phone photographs are not redistributed. `data/matching/e6_commons_selection.csv` lists each file's Commons
title, uploader, licence, capture date, size and SHA-1, and `e6_commons.py download` fetches them (set `COMMONS_CONTACT`
to your e-mail address, as Wikimedia's User-Agent policy asks). In `scores/e6_recent_phones.csv.gz` images are identified
by their Commons file title. The selection rules were fixed before any detector saw the photographs (see the docstring of
`e6_commons.py`); `e6_checks.py` holds the checks run afterwards.

## History note (2026-11-28)

The repository's history was rewritten on 2026-11-28 to remove six small crops of a Synthbuster image and a RAISE-1k
photograph (non-commercial licences) that the first commit had included for a figure. Nothing else changed: every
commit keeps its author, date, message and all other files. Commit identifiers changed accordingly; the ones cited in
the papers map as follows.

| Commit | Before | After |
|---|---|---|
| E3 predictions (Sana 600M, Kandinsky 2.2), 2026-11-23 12:16 ET | `4ecfdaf` | `41be8c4` |
| E3 outcomes, 2026-11-25 | `1994df6` | `712c99b` |
| E4 predictions (blindness test), 2026-11-26 | `8931a68` | `8ae9783` |
| E4 outcomes, 2026-11-26 | `d85eef8` | `c60bc56` |

## Licence

Code: MIT (see `LICENSE`). The overview figure uses a CC0 photograph from Wikimedia Commons and an SDXL image generated
for this purpose (`code/figures/fig1_assets_open/SOURCES.txt`, `make_fig1_assets.py`); no dataset images are distributed.
The scores and lists are derived from GenImage, Chameleon, Synthbuster (CC BY-NC-SA 4.0) and RAISE-1k;
use them under those datasets' terms.

## Citation

```bibtex
@misc{pandey2026dejavaeautoencodertraces,
  title         = {D{\'e}j{\`a} {VAE}: When Do Autoencoder Traces Reveal Generated Images?},
  author        = {Saugat Pandey},
  year          = {2026},
  eprint        = {2611.31036},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.31036}
}
```
