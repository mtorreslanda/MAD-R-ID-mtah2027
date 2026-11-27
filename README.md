# MAD-R-ID — who has the ball, from automatic tracking

For every frame of a football match, say who has the ball: home (`H`), away (`A`) or dead ball (`D`), from
automatic tracking that loses the ball almost half of the time. An ensemble of neural networks trained only on
public matches reads the collective movement of both teams, and a 3-state Viterbi decoder turns it into
possessions.

Built for **More than a Hack 2027** (Metrica Sports), phase 1, on FC Barcelona – Athletic Club:
**37th of 759**. The method is described in the technical document, **[MAD-R-ID.md](MAD-R-ID.md)**.

[![The model on a public match it never saw: panoramic video, the degraded tracking it reads, and its call against the ground truth](media/m7_demo.jpg)](media/m7_demo.mp4)

<sub>Click to play (40 s). SoccerTrack v2, match 128057, minute 10: the panoramic video, the degraded tracking the
model reads (bottom left), and frame by frame its call against the provider's ground truth. The clip was fixed at
minute 10 before looking at the result; its agreement (94 %) is the median over all 40-second windows of the half.</sub>

## Try it on a public match

SoccerTrack v2 (CC BY 4.0) publishes university matches with tracking, per-frame possession and a panoramic
video much like a tactical camera. Match **M7 (128057)** was held out: it was never used to train the networks
or to choose anything. Its tracking is annotated and clean, so the demo first degrades it with the same noise
model used for training (`training/noise.py`) to look like automatic tracking, then runs exactly the submission
pipeline and scores it with the challenge's own metrics.

```bash
pip install -r requirements.txt -r requirements-demo.txt
python demo/download_soccertrack.py --match 128057                 # gated dataset: accept its terms on Hugging Face and log in first
python demo/public_match.py --match 128057 --clean                 # clean tracking + four noise draws
python demo/make_video.py --match 128057 --noise-seed 101 --video data_external/soccertrack/videos/128057/128057_panorama_1st_half.mp4
```

| Tracking the model reads | Ball visible | `spellF1` | `macroF1` | Possessions (predicted / true) |
|---|---|---|---|---|
| clean (annotated) | 82 % | **0.821** | 0.942 | 245 / 258 |
| noise seed 100 (published tracking accuracy) | 52 % | 0.787 | 0.932 | 243 / 258 |
| noise seed 101 (SkillCorner-like broadcast tracking) | 46 % | 0.769 | 0.918 | 237 / 258 |
| noise seed 102 (published tracking accuracy) | 67 % | 0.791 | 0.934 | 250 / 258 |
| noise seed 103 (SkillCorner-like broadcast tracking) | 82 % | 0.815 | 0.943 | 243 / 258 |

`public_match.py` writes one CSV per run with the truth, the prediction and the three probabilities for every
frame. To use the model on your own tracking, build the same arrays (`ball` (N, 2) and `players` (N, S, 2) in
metres with the origin in a corner, `team` (S,) with 0/1, the frame ranges of the halves and the pitch size) and
call `possession.model.Network(...).predict` for each file in `weights/`, then `model.combine` and
`decode.viterbi`, as `run.py` does.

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
| `demo/` | the public-match demo: download SoccerTrack v2, run and score the model, make the video |
| `media/` | the demo clip and its poster |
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

Neither dataset is redistributed here, except the 40-second clip in `media/`: an excerpt of the SoccerTrack v2
panoramic video of match 128057 with our overlays. **Changes made:** for training we converted the tracking to the
challenge's format, added synthetic tracking noise and mapped the providers' per-frame possession fields to
`H`/`A`/`D` (see `training/`). The licensors do not endorse this work.

The tracking-noise ranges for development use statistics of SkillCorner open data (MIT licence).
