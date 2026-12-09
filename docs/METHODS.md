# METHODS

## Feeder and physical model (Stage 1, real OpenDSS)
Unbalanced IEEE 13-bus feeder, pinned from `dss-extensions/electricdss-tst`
(commit `3b20839…`), self-contained line codes vendored in `feeder/`. Baseline
clean power flow converges with bus-phase voltages in **0.961–1.056 p.u.**
(matching the published feeder, including the low phase-C at bus 611 and the
regulator boost at RG60). Three BESS at the spec-mandated nodes, phase-verified
against the pinned source:

| BESS | Bus | Nodes | Connection | Controller voltage |
|---|---|---|---|---|
| BESS_675 | 675 | 1.2.3 | 3-phase wye (ABC) | mean phase-to-neutral p.u. |
| BESS_611 | 611 | 3 | 1-phase C-to-neutral | C-to-neutral p.u. |
| BESS_646 | 646 | 2.3 | 1-phase delta (B–C) | B–C line-to-line p.u. |

**Validated storage wrapper.** Each BESS is an OpenDSS Generator (active power
only, Q=0) commanded each physical interval, with SOC/energy accounting in Python:
one energy update per interval, documented sign convention (kW>0 = discharge/inject,
SOC falls), charge/discharge efficiencies, SOC bounds [0.20, 0.90], initial SOC 0.50.
Terminal power tracks the command to <5% (verified).

**BESS sizing pilot.** Connection-specific local load is computed (675≈843 kW,
611≈170 kW, 646≈230 kW). Candidate ratings are swept under clean and stressed
load factors (1.0, 1.49, 1.64) with discharge and charge at rated; feasibility =
power-flow convergence + hard voltage bounds [0.90, 1.10] + wrapper power tracking.
Line-loading % is recorded but not gated (the stock feeder carries the default
400 A `NormAmps`, which is not a physical ampacity — the real substation line
carries ~550 A). Ratings are selected at ~0.4× local load from feasible
candidates and **locked before dataset generation**:
**BESS_675 = 300 kW, BESS_611 = 50 kW, BESS_646 = 75 kW** — differentiated and
verified (not imposed), with 611 smallest as the spec anticipated.

**Droop controller.** Custom bidirectional voltage-dependent active-power droop
(not an IEEE 1547 compliance claim), reference 1.0 p.u., breakpoints 0.95/1.05,
rate-limited, clipped to rating and available energy. The 0.95–1.05 band is a
study criterion, not an ANSI compliance test.

## Load domains and normalization (Stage 0)
Common canonical schema across `eulp`/`uci`/`opsd`. Area multiplier = group kW /
mean of that area's **reference-day** kW (EULP: training-day mean; UCI/OPSD:
reference-only days). This source-specific exogenous normalization removes
absolute feeder-size differences and isolates profile **shape** — it is not strict
raw-input zero-shot transfer. Reference days are used only for unsupervised
scaling and QC, never for training/selection/fusion/thresholds.

## Scenarios, observability, dataset (Stages 2–3)
Seven classes: 0 normal; 1–3 measurement-channel attack in A1/A2/A3; 4–6
control-channel attack in A1/A2/A3. Thirteen families = 1 normal + 3 areas × 2
channels × 2 waveforms (pulse/ramp). 90-minute episodes (30 clean / 30 disturbance
/ 30 recovery), 1-minute QSTS step, 15-minute loads held piecewise-constant.
Matched clean counterfactuals share exogenous inputs and initial state.
Threat model: **one** compromised channel (one area, one channel) per episode.

Causal simulation contract distinguishes (i) physical voltage, (ii) reported
voltage, (iii) issued command, (iv) received command, (v) applied dispatch,
(vi) measured power, with two solves per tick (pre-dispatch telemetry →
post-dispatch response) and a single SOC update. **Effective** corruption is
labeled per tick (a multiplicative control-channel perturbation has no effect when
the command is ~0 — recorded, not hidden). Per-client features (observable
allowlist only): reported voltage, received command, prior measured response, SOC,
and causal deltas / short rolling statistics; no physical voltage, clean copy,
ideal command, attack flag, oracle residual, or cross-client columns. Source-day
disjoint splits with leakage/support checks.

## Detectors (Stage 4)
Six configurations, trained/tuned on EULP only and **frozen** before any external
inference: (1) local-only RF (per client), (2) centralized RF, (3) uniform soft
voting, (4) class-recall-weighted hard voting (weighted one-hot indicator),
(5) class-recall-weighted soft voting (**proposed**), (6) **mandatory SplitNN
AvgPool** (three jointly-trained local MLPs → neuron-wise mean of 6 cut
activations → global MLP → 7 logits; joint backprop verified to reach every local
encoder). Reliability weights r_ic = validation per-class recall, with
uniform/zero-support fallbacks and abstention. Three seeds (42/43/44). Evaluated
separately on EULP-test, UCI, OPSD with macro-F1, balanced accuracy, binary
FA/miss, episode detection rate/delay, calibration (Brier), and percentage-point
change vs EULP.

## Closed-loop RAMS (Stage 5)
Five matched policies — clean, attacked-no-mitigation, oracle, predicted-ungated,
predicted-gated — driven by the EULP-validation-selected weighted-soft detector.
State machine NORMAL → MITIGATION with persistence/cooldown. Mitigation modes:
measurement attack → act on a sample-and-hold **historical** voltage (not corrupted
telemetry); control attack → **trusted local** mode bypassing the compromised
command path (local sensor trusted by assumption; used for actuation only, never as
a detector feature). The learned policy never accesses labels, attack onset/end, or
unavailable simulator measurements. Physical metrics vs matched clean: mean/max
absolute deviation, study-band violation minutes, integrated excess deviation,
recovery time, and false interventions on normal episodes.

## Release (Stages 6–7)
Publication figures (vector PDF + 320-dpi PNG), machine-readable tables, SHA-256
of every file, `artifact_manifest.json`, forbidden-content scan, acceptance gates,
and a versioned archive. In non-publication mode every figure/table is stamped and
`publication_ready=false`.
