# MODEL CARD

## Task
Seven-class event-location classification on a wide-area volt-watt control loop:
0 normal; 1–3 measurement-channel attack in A1/A2/A3; 4–6 control-channel attack
in A1/A2/A3. Binary (attack/no-attack) and location labels are **derived** from
the joint 7-class scores. Inputs are observable, causal, per-client features only.

## Models
- **Local RF** (per client): 100-tree RandomForest, `balanced_subsample`, small
  depth/min-leaf grid tuned on EULP validation (macro-F1), then frozen.
- **Centralized RF**: concatenated 3-client features — accuracy reference, **not**
  a privacy guarantee.
- **Fusion** over the frozen local RFs: uniform soft; class-recall-weighted hard
  (weighted one-hot indicator — not scalar×class-id); class-recall-weighted soft
  (proposed). Reliability weight r_ic = validation per-class recall; zero-support
  and all-zero cases fall back to uniform; no-client case abstains.
- **SplitNN AvgPool** (mandatory): 3 local MLPs (hidden 64,32 → 6 cut activations,
  ReLU), neuron-wise mean across clients, global MLP (hidden 32 → 7 logits), Adam
  lr 1e-3, batch 128, ≤100 epochs, early stopping patience 15, best checkpoint
  restored. Joint gradient flow to every local encoder is asserted each run
  (`outputs/models/*/splitnn_gradient_check.json`). Single-process logical
  simulation — **no** real distributed transport and **no** formal privacy claim.

## Training / freezing discipline
Trained and selected on EULP only (seeds 42/43/44). All checkpoints, preprocessing,
reliability weights, class mapping and thresholds are frozen before UCI/OPSD
inference. External domains have zero train/val rows (enforced and checked).

## Efficiency (reported, not a network-latency claim)
Train time, per-sample inference latency (median/p95), model size on disk, and
inference activation payloads: SplitNN 6×float32 = 24 B/client; RF soft 7×float32 =
28 B/client; RF hard vote 1 class id. SplitNN training additionally communicates
forward+backward (gradient) payloads, counted separately from inference.

## RAMS policy
Prediction-triggered recovery with the EULP-validation-selected weighted-soft
detector; trusted-sensor mitigation (measurement-history substitution; trusted-local
command bypass). Never reads labels, attack onset/end, or unavailable simulator
measurements.

## Limitations
- The shipped run uses **synthetic** load profiles (NON-PUBLICATION); absolute
  numbers are illustrative of the pipeline, not scientific findings.
- Weighted voting is prior art; no algorithmic originality is claimed.
- Few independent source days → report uncertainty; source day/episode is the
  independent unit, not minute rows.
- Domain shift mixes geography, aggregation scale, building mix, data origin and
  year; it is not a causal isolation of any single factor.
- No scalability, formal-privacy, standards-compliance, dynamic-stability,
  digital-twin, or field-deployment claims. QSTS is not EMT/transient stability.
