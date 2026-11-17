# MAD-R-ID — More than a Hack 2027, phase 1 (ball possession)

For every frame of the tactical video of BAR-ATH, say who has the ball: `H`, `A`, `D` (dead ball), or `X`
outside the two halves. The labels come from the provided automatic tracking (ATD) through an ensemble of
neural networks trained only on **other matches** with public possession labels, and a 3-state Viterbi
decoder.

The method is described in the technical document, **[MAD-R-ID.md](MAD-R-ID.md)**.

## Reproduce the submission

Python 3.12, CPU only. Under a minute and about 2 GB of memory.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt            # Windows: .venv\Scripts\pip install -r requirements.txt
.venv/bin/python run.py --data /path/to/data_bundle --out MAD-R-ID.csv
.venv/bin/python evaluation/validate_submission.py MAD-R-ID.csv
```

`--data` is the folder the challenge data was unpacked into, laid out as in the official repository
(`tactical/` with the ATD and the Smart Tagging). `run.py` reads the tactical ATD (metadata and raw tracking)
and, from the Smart Tagging, only the two kick-off phases. Alternatively set `MTAH_DATA_DIR` and omit
`--data`.

Expected output, identical on every run:

```
MAD-R-ID.csv: valid · sha256 625fd51c8f49f9ccb43d80afb5b86f594d76360b35bb19aa9a4aed8326b66740
```

Checked on Windows 11 (x86-64, Python 3.12) in a fresh environment, with 1 to 16 CPU threads. The file is
written with `\n` line endings on every system. The decoded labels do not change when the probabilities are
perturbed by a relative 1e-5, far more than the floating-point differences expected between machines.

## Contents

| Path | What |
|---|---|
| `run.py` | ATD → features → 10 networks → geometric mean → Viterbi → CSV |
| `possession/atd.py` | reads the ATD into arrays indexed by video frame (`video_frame = frame_id - 1`) |
| `possession/features.py` | per-player and match-level features at 5 Hz |
| `possession/model.py` | set network + bidirectional TCN, inference by overlapping windows, ensemble |
| `possession/decode.py` | 3-state Viterbi with switching costs |
| `possession/tagging.py` | start of each half's kick-off phase from the Smart Tagging |
| `weights/` | the 10 trained networks (`aux_s0-4`, `carrier_s0-4`) |
| `training/` | how the networks were trained: external data loaders, tracking noise, training loop |
| `figures/` | the figures of the technical document |
| `games.py`, `evaluation/` | unchanged from the official repository (paths, halves, file validation) |

## Retraining (optional)

Not needed to regenerate the file. It needs the public external datasets: Sportec/DFL open data
(`MTAH_SPORTEC_DIR`) and SoccerTrack v2 (`MTAH_ST_DIR`), see `training/external.py`.

```bash
python training/train.py weights/aux_s0.pt --seed 0                    # seeds 0-4
python training/train.py weights/carrier_s0.pt --seed 0 --carrier 0.3  # seeds 0-4
```

GPU training is not bit-identical between runs, which is why the trained weights are published.

## Data and attribution

No match data is in this repository; the provided assets are licensed for the competition only.

The networks in `weights/` were trained on two public datasets, used under the
[Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/):
- **Sportec / DFL open data**: Bassek, M., Rein, R., Weber, H. & Memmert, D. (2025). An integrated dataset of
  spatiotemporal and event data in elite soccer. *Scientific Data* 12, 195.
  [doi:10.1038/s41597-025-04505-y](https://doi.org/10.1038/s41597-025-04505-y); data:
  [doi:10.6084/m9.figshare.28196177](https://doi.org/10.6084/m9.figshare.28196177). Data owner: Deutsche Fußball Liga (DFL).
- **SoccerTrack v2**: Scott, A. et al. (2025). SoccerTrack v2: a full-pitch multi-view soccer dataset for game
  state reconstruction. arXiv:2508.01802. Data:
  [huggingface.co/datasets/atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) (v1.2).

Neither dataset is redistributed here. **Changes made:** for training we converted the tracking to the
challenge's format, added synthetic tracking noise and mapped the providers' per-frame possession fields to
`H`/`A`/`D` (see `training/`). The licensors do not endorse this work.

The tracking-noise ranges for development use statistics of SkillCorner open data (MIT licence).
