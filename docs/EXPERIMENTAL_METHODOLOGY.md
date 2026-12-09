# Experimental Methodology — FML v4.2 Phase B

Simulation-only cyber-physical study. This document is the methods-of-record for the
publication run; it also records the Phase B pre-execution corrections and the limitations
the experiments exposed. Nothing here is tuned against held-out test outcomes.

## 1. Feeder, DER and controller
- **Feeder:** unbalanced IEEE 13-bus (OpenDSS / OpenDSSDirect.py), fixed topology-derived
  inventory of valid node-phase voltages (sourcebus excluded). Matched node identity/order
  is verified when comparing trajectories.
- **BESS:** three units — 675 (3-phase, 300 kW), 611 (1-phase C, 50 kW), 646 (B–C, 75 kW),
  sized on a load-relative target fraction (thermal gate kept *informational* — no
  thermal-feasibility claim, conductor ampacities unavailable). Validated-storage wrapper via
  Generator elements with Python SOC accounting (simplified energy model, documented).
- **Supervisory control:** bidirectional voltage-dependent active-power droop (ref 1.0,
  breakpoints 0.95/1.05), command computed from each unit's *reported* terminal voltage.

### Controller equivalence (why always-local wins — structural, not tuning)
The supervisory droop law maps reported voltage → command. The **always-local** baseline
applies the *same* droop law to the *trusted local* voltage. The only attack surface is the
communication channel (measurement or control). Therefore, when channels are clean, the two
coincide; when channels are attacked, permanently using the local measurement reproduces the
clean supervisory behaviour, with no detection delay and no false triggering. The current
architecture contains **no supervisory coordination objective** (e.g. inter-area setpoint
optimization) that local droop cannot achieve autonomously. This is documented as the reason
detector-gated fallback cannot beat permanent local control here; we did **not** weaken
always-local or alter the threat model to disadvantage it.

## 2. Threat model and scenarios
- **7 classes:** 0 normal; 1–3 measurement-channel attacks on areas A1/A2/A3; 4–6
  control-channel attacks on A1/A2/A3.
- **13 scenario families:** 1 normal + 3 areas × 2 channels × 2 waveforms (pulse, ramp).
- Original **multiplicative** scenarios retained as the primary families. Distinction kept
  between scheduled disturbance, effective signal corruption, equipment response and
  feeder-wide physical consequence (these are not equated).

## 3. Data domains and partitions (frozen before training/gate selection)
| Domain | Source | Role | Days |
|---|---|---|---|
| EULP | NREL ResStock+ComStock AMY2018 (OK) | train/val/test | 14 / 7 / 7 |
| UCI | 2014 Portugal load diagrams | external ref/test | 7 / 7 |
| OPSD (bounded) | 2020 Germany household grid-import, cap 3.0× | external ref/test | 7 / 7 |
| OPSD (raw) | same OPSD days, **uncapped** stress arm | external ref/test | 7 / 7 |

- **Freshness (audit fix):** all dates inspected during Phase A/A+ smoke — including OPSD
  **2017-02-19** — are frozen in `manifests/inspected_dates.json` and **excluded** from the
  Phase B partition (`src/dates.py` → `select_roles`). Old-v4 test dates are also excluded.
  Confirmed: no inspected date appears in the publication partition.
- EULP area mapping: A1 = single-family detached, A2 = medium office,
  A3 = 0.5·norm(multifamily)+0.5·norm(retail); train-day-only normalization.
- OPSD bounded vs raw evaluate the **same** 7 OPSD days, differing only by the 3.0× cap, for
  a controlled comparison. Bounded OPSD is described as *bounded*, not *electrically feasible*.

## 4. Features and leakage control
- Shared `FeatureBuilder` used **identically** offline (dataset build) and online (RAMS) —
  determinism verified (max offline/online diff = 0). 8 causal features/client
  (`rep_v, recv, measp_lag1, soc, d_rep_v, d_recv, roll_mean_rep_v, roll_std_rep_v`), ROLL=5,
  ddof=0; no privileged/ground-truth/future leakage.
- Leakage gates (enforced in Stage 2): per-(episode,time) key unique; EULP source-day
  split-disjoint; external domains contribute **zero** training rows; all 7 classes present
  in train; whole matched episode rejected if any tick fails to converge.

## 5. Detection models (no new architectures added)
Local RF per client; centralized RF; uniform-soft; weighted-hard; **weighted-soft
(class-reliability-weighted, proposed)**; SplitNN AvgPool (jointly-trained vertical FL);
conventional non-ML voltage-rule binary baseline (threshold validation-selected:
`max_a(|d_rep_v| + |rep_v − roll_mean_rep_v|) ≥ thr`). Three seeds (42/43/44); all nominal
and unseen-severity evaluations use all 6 configs × 3 seeds. Detector seed for closed-loop
mitigation selected by **validation** macro-F1 (seed 43, 0.887).

## 6. RAMS controller (Phase B corrections)
Closed-loop state machine NORMAL → SUSPECTED → UNCERTAIN → MITIGATION → RECOVERY, with
mitigations measurement-history-substitution and trusted-local-bypass. Corrections:
- **Evidence before admission:** detector evidence is evaluated *before* any observation is
  admitted to trusted history; anomalous observations are not learned.
- **History aging by actual timestamps:** frozen history expires by each observation's own
  timestamp; a new snapshot cannot reset apparent age.
- **Area *and* channel confidence enforced:** targeting requires both area-confidence ≥ 0.50
  and channel-confidence ≥ 0.60 (channel-conf ≥ 0.5 by construction, so the threshold must
  exceed 0.5 to bind); otherwise UNCERTAIN (bounded fallback).
- **Class-consistent retargeting:** an active target changes only after the new (area,channel)
  is consistent for the persistence window.
- **Oracle** defined as true-class/timing informed; it still obeys physical constraints and
  the shared state machine (a delayed oracle-informed reference, **not** a universal upper
  bound) — stated explicitly.
- **Fixed gate renamed** "fixed aggregate-anomaly gate" (threshold on the sum of six attack
  scores) to avoid implying identity with v4's max-joint-score rule.

## 7. Gate selection (validation-only, closed-loop)
24-setting threshold×persistence grid on **EULP validation only**. (i) Corrected offline
screen with proper semantics — pre-disturbance triggers penalized (not counted as success),
correct activation requires predicted class = true class, miss/delay penalized; (ii)
top-3 shortlist run through the **actual RAMS controller closed-loop** on EULP validation
episodes; (iii) final operating point selected on a predeclared objective combining physical
voltage deviation, correct activation and false interventions. Selected: threshold 0.8,
persistence 2 (the shortlist's higher-correct-rate 0.7/5 candidate was rejected for a 0.57
false-intervention rate). All detector/preprocessing/reliability/threshold/controller
settings frozen before test. No selection against test outcomes.

## 8. Physical metrics and QC
Feeder-wide deviation from matched clean over whole-episode / disturbance / post windows;
elapsed and attack-attributable violation minutes; pre-onset deviation. **Discriminative
recovery** classes: no-material-excursion / recovered / not-recovered / invalid (reported
conditional on a material excursion; material = post-onset peak > max(2×tol, 0.005) p.u. or an
attack-attributable violation). **Stage-5 convergence QC** applies to every policy trajectory
(whole matched episode excluded if any policy tick fails); Stage 5 **reuses the accepted
persisted episode manifest** rather than reconstructing episodes.

## 9. Intervention accounting
Separate metrics: correct area, correct channel, correct area-and-channel (joint), incorrect
targeting, pre-disturbance override, missed, first-intervention delay, intervention duration,
requested override, **realized dispatch change vs no-mitigation**, formal mitigation
transitions. False intervention counts only anomaly-triggered overrides with a *realized*
dispatch change on a normal episode, and **excludes** permanent always-local operation, which
is reported as operating-mode occupancy.

## 10. Statistics
Source-day-grouped **bootstrap** (2000 replicates; independent unit = source day) for
detection CIs; day×seed SD also reported. With 7 primary test days/domain the intervals are
honestly wide. 7 normal-only episodes/domain (28 total) — below the 30/domain target because
the frozen partition yields one normal family per test day; reported as a limitation, not
expanded post hoc.

## 11. Reproducibility
SHA-256 provenance; resume signature bound to config, source modules, driver, BESS ratings,
selected seed, episode IDs **and** fitted model bytes, reliability weights, processed profile
hashes, feeder files and the episode manifest (changing any invalidates stale progress).
Isolated output dirs (`outputs_check/` for pre-execution smoke, `outputs_pub/` for
publication). Release manifest generated over the **exact** packaged file set and re-verified
by re-reading the archive (every member hash checked; zero missing, zero mismatch required).
Upstream dataset SHA-256 + licenses recorded. v4 / Phase A / Phase A+ artifacts preserved
unchanged. Pre-execution gate: `FINAL_PREEXECUTION_CHECKS.md` /
`phaseB/preexecution_acceptance.json` (0 critical failures).
