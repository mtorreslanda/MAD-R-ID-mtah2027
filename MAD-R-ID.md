# Ball possession from automatic tracking

*A set-based temporal network trained on public matches and applied blind to FC Barcelona – Athletic Club,
labelling every frame as home possession, away possession or dead ball.*

More than a Hack 2027 · Phase 1 · Technical document · Team **MAD-R-ID**: Felipe Andrés Cruz Méndez, Anton Rivera
Evseeva, Miguel Ángel Castro Torreslanda. Code: this repository (`run.py` regenerates `MAD-R-ID.csv`).

> **Summary.** The task is to decide, for every frame of FC Barcelona – Athletic Club, whether Barça has the ball,
> Athletic has it, or the ball is dead. Our input is the automatic tracking provided with the match (positions of
> players and ball), and it is incomplete: the ball is missing on about 40 % of the graded frames and player
> tracks break and restart. Since no part of the match may be labelled, we learn possession from **15 public
> matches with provider labels**, degrading their tracking to resemble an automatic tracker. A set-based temporal
> network reads the collective behaviour of both teams, ten such networks are combined, and a Viterbi decoder
> turns their output into possessions.

| `spellF1` on two held-out public matches | Frames of the provided match used for training, tuning or selection | Networks in the ensemble | Run time (laptop CPU, deterministic) |
|---|---|---|---|
| **0.802** | **0** | **10** (2 architectures × 5 seeds) | **< 1 min** |

**Pipeline**

```
1 Input          2 Features              3 Model                    4 Ensemble           5 Decoding
Tactical ATD  →  13 per player +      →  set encoder +           →  10 networks,      →  3-state Viterbi
(automatic)      11 match-level, 5 Hz    temporal network ±25 s     geometric mean       → H / A / D labels
                                                                                          ↑
                                                         Smart Tagging: kick-off phase of each half
                                                         (dead ball before it; decoded by the model from it)
```

**Output on FC Barcelona – Athletic Club** (share of graded frames in the submitted file; blind run, no ground
truth of this match involved): home (Barça) 32.4 %, away (Athletic) 22.4 %, dead ball 45.2 %; 262 possessions.

## 01 Problem setting

Three properties of the provided data determine the design:

- **Intermittent ball.** In the automatic tracking (ATD) the ball is absent on about 41 % of the graded frames,
  mostly in congested or aerial play, which is precisely where possession changes.
- **No stable identities.** 22 players are spread over 46 track slots: tracks break and restart, so no slot can be
  assumed to follow the same player.
- **No in-match supervision.** No part of the match may be labelled. The model has to be learned on other matches
  and applied to this one blind.

> **Key idea.** Possession leaves a signature in collective movement even when the ball is not observed: the team
> in possession advances and stretches its shape, while the defending team retreats, compacts and presses the ball
> carrier. The model is designed to read that signature, with the ball as one more input when it is available.

![Input representation](figures/fig1_input.png)

*Figure 1. One instant of a public match (SoccerTrack), zoomed around the ball, with some of the quantities the
model computes for each player at 5 Hz.*

**13 features per player**, in the attacking direction of the player's team: position and velocity; distance and
bearing to the ball, and velocity relative to it; distance to the nearest opponent, opponents within 5 m, opponents
closing in; distance to the nearest team-mate. **11 match-level features**: ball observed or not, ball speed, ball
outside or near the lines; time since the ball was last observed and until it is next observed; pace of play and
share of stationary players (indicative of stoppages). The attacking direction of each team is not provided; we
infer it per half from the mean position of its players. Full definitions in Appendix A.

## 02 Model architecture

A shared per-player encoder, permutation-invariant pooling per team, and a bidirectional temporal convolutional
network over the whole sequence:

```
players present (any number, any order)
  → shared encoder: per-player MLP 13 → 64 → 64, same weights for every player
  → per team: masked mean and max over its players                  (4 × 64)
  + 11 match-level features
  → temporal model: bidirectional TCN, 64 channels, kernel 5, dilations 1–32 (±25 s)
  → p(home, away, dead) per sample
auxiliary tasks, training only: ball position now / +0.5 s / +1 s (all networks); ball carrier (5 of 10)
```

- **Why a set model.** Because tracks break and slots carry no identity, each team is treated as an unordered set:
  a shared encoder describes every player and the team is summarised by the mean and maximum over the players
  present. The output is invariant to the number of tracks, to slot order and to identity switches (in the spirit
  of Kim et al. 2023). Home and away are swapped at random during training, so the model has no side bias.
- **Why ±25 s of context.** During a ball gap, the owner has to be inferred from what happens before and after:
  who attacks, who presses, where the ball reappears. A temporal convolutional network with dilations 1–32 covers
  25 s in each direction; Borghesi et al. (2023) used the same family for the same three classes. A ±50 s context
  performed worse.
- **Why auxiliary tasks.** Predicting the true ball position (now, +0.5 s, +1 s; loss weight 0.3) forces the
  network to track the ball implicitly through gaps; it improved both the score and the robustness to missing
  ball. The ball-carrier head (weight 0.3) helps most on Sportec and with no ball at all. Neither is used at
  inference.

**Ensemble.** Both architectures (with and without the ball-carrier head) are trained with five random seeds each.
For every frame, the ten probability vectors are combined by their normalised geometric mean, i.e. the mean of
their logarithms. Unlike a majority vote, this preserves each network's confidence: a confident network weighs more
than an uncertain one, and strong disagreement lowers the ensemble's confidence instead of being resolved by a
count. Increasing the ensemble from 6 to 10 networks reduced variance without degrading any development bank.

> **Key idea.** Seeds differ in initialisation, in the sampling of training windows and in the random team swaps,
> so their errors are only partly correlated; averaging in log-space cancels much of that variance while keeping
> well-supported decisions sharp.

## 03 From probabilities to possessions

Frame-wise decisions fluctuate, and under `spellF1` each fluctuation becomes a spurious possession. A Viterbi
decoder converts the probabilities into contiguous segments.

![Decoder](figures/fig2_decoder.png)

*Figure 2. Top: ensemble probabilities. Below: frame-wise maximum, decoded output and provider labels (90 s of a
SoccerTrack development match, with degraded tracking). Over the whole of this match the decoder reduces 466 label
changes to 317, against 358 in the ground truth.*

**Viterbi decoding.** The decoder finds the label sequence that minimises the negative log-probability of the
frames plus a cost of 16 for each change of owner and 16 for each entry into or exit from dead ball. A change is
kept only if the new label remains more likely long enough to pay that cost: about 0.3 s when it is ten times more
likely, about 0.9 s when it is twice as likely, and never when the two are comparable. Each half is decoded
independently.

**Choice of the cost.** The costs were selected with the same pre-registered rule as every other component, on a
grid (owner change 4–64, dead ball 8–64) scored on the development matches; 16 / 16 was best. Before submission we
searched a finer grid of 1,600 settings on training matches: the best (owner change 10) gained only +0.003 on
development, below our +0.010 threshold, and lost 0.007 without ball, so 16 / 16 was retained. Lower costs admit
spurious switches; higher costs suppress genuine short possessions.

> **Key idea.** The switching cost acts as a minimum-evidence requirement: transient fluctuations cannot pay it,
> sustained changes of possession can.

**Possession rules implemented**

| Situation | Treatment |
|---|---|
| Ball in play or dead | `D` follows the training labels' "ball not alive". Stoppages are recognised from the players: walking or standing, regrouping, ball missing or outside the pitch. |
| Loose or contested ball | Possession stays with the last team in control, as the challenge defines it and as our training labels are built. |
| Touches, deflections, aerial duels | Do not change possession by themselves; the owner changes only if the other team remains more likely long enough to pay the switching cost. |
| Restarts | The next possession is assigned to the team the model sees restarting play; there is no hand-written restart rule. |
| Start of each half | Frames before the Smart Tagging `Kick Off (Start)` phase are `D` (warm-up, players walking on); within that phase the model determines when play starts. |
| Outside the two halves | `X` (not graded). |

## 04 Training data: external matches only

All labels come from the dataset providers; we created none. Nothing from the provided match is used for training,
tuning or model selection.

| Dataset | Licence | Labels | Amount |
|---|---|---|---|
| Sportec / DFL open data (Bassek et al. 2025) | CC BY 4.0 | Per-frame `BallStatus` (alive / dead) and `BallPossession` (home / away) of the official DFL position data (TRACAB tracking), as published | 7 Bundesliga and 2. Bundesliga matches |
| SoccerTrack v2 (Scott et al. 2025) | CC BY 4.0 | Per-frame `ballStatus` (home / away / neutral / ball out) of the provider's tracking file | 8 university matches (the 8 of 10 that carry a per-frame owner) |

Conversion to the challenge format: `D` where the ball is not alive, otherwise the owning team; while the ball is
alive and unowned, possession stays with the last owner.

**Split of the 15 matches** (each match has a single role):

| Role | Sportec (DFL match IDs) | SoccerTrack (provider IDs) |
|---|---|---|
| Training (9) | J03WMX, J03WN1, J03WOH, J03WOY, J03WPY | 118575, 118576, 118577, 118578 |
| Development (4): checkpoints and all design choices | J03WQQ, J03WR9 | 117092, 117093 |
| Test (2): never used for selection | — | 128057, 128058 |

The selection rule was fixed before any result was seen: highest `spellF1` on SoccerTrack development, with
Sportec as tie-break. SoccerTrack leads because its possession convention is closer to the challenge's; DFL labels
are much more fragmented (about 50 possessions per 10 minutes).

## 05 Simulating automatic-tracking errors

External tracking is much cleaner than an automatic tracker: the ball is almost always present and players are
never lost. A network trained on it directly would depend on a ball it will not have. We therefore degrade the
inputs during training, drawing fresh parameters for every match and copy from ranges taken only from external
sources: the published accuracy of optical tracking (Linke et al. 2020), the association between ball absence and
slow play (Vidal-Codina et al. 2022), and the ball statistics of automatic broadcast tracking of other matches
(SkillCorner open data, MIT). Where no figure is published, the ranges are deliberately wide.

![Noise](figures/fig3_noise.png)

*Figure 3. One minute of a public match: the provider's ball trajectory and the degraded version used for training
(gaps and position error).*

| Degradation | Range per draw | Degradation | Range per draw |
|---|---|---|---|
| Player position error (slow drift) | 0.1–0.6 m | Frames without ball | 10–70 % |
| Player smoothing | 1–60 frames | Ball gap length (median) | 1–20 s, random or in slow play |
| Missing players | 0–15 %, in 1–10 s pieces | High balls (> 1.5 m) lost | in about half of the draws |
| Ball position error / smoothing | 0.1–1.0 m / 1–9 frames | Ball flicker inside gaps | up to 25 % of ball segments |
| Ball outside the pitch | up to 3 % of frames | False ball jumps of 5–30 m | up to 0.5 % of frames |

Each training match is used with 6 independent draws; development matches use 4 other draws, half of them with the
SkillCorner-based ball ranges.

## 06 Experiments and design decisions

Each candidate change was evaluated on the development matches against a criterion written down before its result
was known. Most were rejected.

![Progression](figures/fig4_progression.png)

*Figure 4. `spellF1` on the development matches after each retained change. "Single network" is the mean of two
seeds of the base architecture.*

![Experiments](figures/fig5_experiments.png)

*Figure 5. Effect of each change on SoccerTrack development, relative to the model current at the time. Dark:
retained; grey: rejected. For changes tried in several variants, the best variant is shown. The ball-carrier head lost 0.003 here but gained 0.008 on Sportec and 0.010 without
ball; the alternative decoder costs gained less than the +0.010 threshold and lost 0.007 without ball.*

**Selection protocol.** Before each round we recorded what would be tested and the result required to keep it: for
a single component, at least +0.005 on SoccerTrack development, averaged over two seeds. For the final round, given
that two ensembles of three networks differ by about 0.007 through seed variation alone, the threshold was raised
to +0.010. The two test matches were never used for selection.

**Findings.** With nine training matches, additional capacity did not pay off: attention between players and a
longer temporal context both performed worse, and rule-based possession features did not improve the score. The
gains came from auxiliary supervision on the ball and from ensembling.

## 07 Results on external matches

The provided match cannot be scored, so performance is measured on public matches under the same simulated tracking
errors.

| `spellF1`, 2 test matches (final model, single evaluation) | `macroF1`, same test matches | `spellF1`, SoccerTrack development | Recall of dead-ball frames (SoccerTrack development) |
|---|---|---|---|
| **0.802** | **0.939** | **0.790** (Sportec 0.672) | **90 %** |

![Results](figures/fig6_results.png)

*Figure 6. Left: development score under standard degradation, with 50 % more ball gaps, and with no ball at all
(2 matches × 4 draws per dataset). Right: share of true possessions recovered (same team, IoU ≥ 0.5) by duration,
SoccerTrack development.*

> **Key idea.** Removing the ball entirely costs only 0.04–0.05 `spellF1`, which confirms that most of the signal
> comes from the players. Long possessions are almost always recovered; the remaining errors concentrate in
> possessions shorter than 3 s, where a controlled touch and a deflection are hard to separate from tracking alone.

## 08 Assets: used and dropped

| Asset | Status | Use |
|---|---|---|
| Tactical ATD (players, team, ball) | Used | The input of the model. |
| Smart Tagging | Partly | Only its two `Kick Off (Start)` phases, to locate the start of play in each half. Nothing else. |
| Half boundaries (`games.py`, DATA.md) | Used | Which frames are decoded; `X` outside the two halves. |
| Public 5-minute ground truth | Check only | Only to verify the pipeline (well-formed file, frame alignment, label semantics), as the rules intend. Never used for training, tuning or selection. |
| Tactical video | Dropped | A public ball detector (WASB, Tarashima et al. 2023) found ≤ 10 % of the balls on another camera (SoccerTrack); adapting it to this video would have required training on the provided match. |
| Broadcast video and its ATD | Dropped | Separate timeline with cuts and replays; a third of its frames have no homography. |
| Homography | Not needed | The model works in pitch coordinates. |

## 09 Limitations

- **Convention gap.** External labels do not follow the challenge's convention exactly (Sportec much more
  fragmented, SoccerTrack closer). We expect a lower score on the provided match than on the external banks.
- **Simulated noise is not the real ATD.** Real failure modes (identity switches, long gaps during camera pans,
  people off the pitch) are only approximated by the ranges of section 05.
- **Short possessions.** About three quarters of the possessions we miss last less than 8 s (Figure 6).
- **Kick-offs.** Immediately before a kick-off the model already sees the kicking team in possession, so the first
  possession of a half may start a few seconds early.
- **No image information.** Using the video would have required adapting a ball or touch detector to this camera,
  i.e. training on the provided match, which the rules do not allow. The model therefore cannot see aerial balls,
  touches or deflections, and long gaps are bridged from player movement only. With labelled video of other matches
  from similar cameras to train such a detector, we expect the score could rise, especially on short possessions.
  Likewise, camera cuts and replays in the broadcast video mostly occur during stoppages and could help detect dead
  ball, but exploiting them would also have required training on the provided match (and aligning its timeline,
  for which no mapping is provided).
- **Small labelled pool.** Nine training matches. With more time we would add further public tracking with
  possession labels, train a second-stage model on out-of-fold predictions, and use a decoder with explicit
  possession durations.

## 10 Reproduction

```
pip install -r requirements.txt                    # Python 3.12, CPU only
python run.py --data /path/to/data_bundle --out MAD-R-ID.csv
python evaluation/validate_submission.py MAD-R-ID.csv
```

The run is deterministic: sha256 `625fd51c8f49f9ccb43d80afb5b86f594d76360b35bb19aa9a4aed8326b66740`, under a minute
and about 2 GB of memory on a laptop CPU. We verified it in a fresh environment from a clean copy of the repository,
with 1 to 16 CPU threads. The 10 trained networks are in `weights/`; `training/` contains the code that trained
them (see the README, "Retraining"). The code was written with the help of an LLM-based coding assistant.

## 11 References

- Bassek, M., Rein, R., Weber, H. & Memmert, D. (2025). An integrated dataset of spatiotemporal and event data in
  elite soccer. *Scientific Data*, 12, 195.
- Borghesi, M., Costa, L. D., Morra, L. & Lamberti, F. (2023). Using temporal convolutional networks to estimate
  ball possession in soccer games. *Expert Systems with Applications*, 223.
- Kim, H. et al. (2023). Ball trajectory inference from multi-agent sports contexts using set transformer and
  hierarchical Bi-LSTM. *KDD*.
- Linke, D., Link, D. & Lames, M. (2020). Football-specific validity of TRACAB's optical video tracking systems.
  *PLoS ONE*.
- Scott, A. et al. (2025). SoccerTrack v2: a full-pitch multi-view soccer dataset for game state reconstruction.
  arXiv:2508.01802.
- Tarashima, S. et al. (2023). Widely applicable strong baseline for sports ball detection and tracking. *BMVC*.
- Vidal-Codina, F. et al. (2022). Automatic event detection in football using tracking data. *Sports Engineering*.

Data: Sportec / DFL open data and SoccerTrack v2 under CC BY 4.0, converted and degraded as described above (neither
is redistributed); SkillCorner open data (MIT) only for noise statistics. Full attribution in the README.

## Appendix A. Input features

All features are computed from the tactical ATD only, at 5 Hz. Per-player features are computed the same way for
both teams, so swapping the teams swaps `H` and `A`. Velocities use the positions two frames before and after.
Missing values (for example, no ball) are set to 0; the `ball` feature flags them. Each feature is standardised with
the mean and standard deviation of the training data (stored with the weights). Names as in
`possession/features.py`.

**Per player (13)**, for every player present, in the attacking direction of the player's team:

| # | Name | Definition | Unit |
|---|---|---|---|
| 1 | `x_att` | Position along the pitch, towards the opponent's goal, from the centre | m |
| 2 | `y` | Position across the pitch, from the long axis | m |
| 3 | `vx_att` | Velocity towards the opponent's goal | m/s |
| 4 | `vy` | Lateral velocity | m/s |
| 5 | `speed` | Speed | m/s |
| 6 | `d_ball` | Distance to the ball (capped at 60; 60 when the ball is not observed) | m |
| 7 | `ball_dx` | Ball position relative to the player, towards the opponent's goal | m |
| 8 | `ball_dy` | Ball position relative to the player, across the pitch | m |
| 9 | `vrel_ball` | Speed of the ball relative to the player (low when they move together) | m/s |
| 10 | `opp1` | Distance to the nearest opponent (capped at 60) | m |
| 11 | `n_opp5` | Number of opponents within 5 m | count |
| 12 | `opp_converging` | Opponents within 15 m running towards the player (faster than 2 m/s, heading within ~45°) | count |
| 13 | `mate1` | Distance to the nearest team-mate (capped at 60) | m |

**Match level (11)**, one value per instant:

| # | Name | Definition | Unit |
|---|---|---|---|
| 1 | `ball` | Ball observed in this frame | 0 / 1 |
| 2 | `ball_speed` | Ball speed | m/s |
| 3 | `since_ball` | Time since the ball was last observed (capped at 30) | s |
| 4 | `until_ball` | Time until the ball is next observed (capped at 30) | s |
| 5 | `pace` | Mean speed of all players: pace of play | m/s |
| 6 | `still` | Share of players slower than 1 m/s: indicative of stoppages | share |
| 7 | `out` | Signed distance of the ball outside the pitch (negative inside) | m |
| 8 | `d_touchline` | Distance of the ball to the nearest touchline | m |
| 9 | `d_goalline` | Distance of the ball to the nearest goal line | m |
| 10 | `n_zone_all` | Players of both teams within 8 m of the ball | count |
| 11 | `by` | Distance of the ball to the pitch's long axis (central or wide) | m |
