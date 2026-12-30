# Experiments

What has been measured while training an agent to play 2048, so that a
result is not rediscovered or a dead end re-run. Commit messages say why a
change was made; this file records what the numbers were.

Last updated 2026-12-30.

## How these numbers were produced

All scores are **masked greedy play**: `model.predict(deterministic=True)`
choosing only among legal moves, via `evaluate.py`. Unless stated otherwise,
each figure is **300 games on seeds 5000-5299**, and `+/-` is the standard
error of the mean.

Training runs are 10M steps unless stated, with `ppo_train.py` defaults of the
time plus `--n-envs 8 --n-steps 256`, 64 filters, 4 residual blocks,
batch size 256, 4 epochs, lr 3e-4.

Rules worth keeping to:

- **At least 300 games.** Seed choice alone moves the mean by ~700 points; one
  checkpoint scored 6,265 on seeds 1000-1099 and 6,991 on 5000-5299.
- **Never rank checkpoints on the games used to select them.** An apparent
  best-of-ten intermediate checkpoint lost to the final model on fresh seeds.
- **Training-time metrics have pointed the wrong way three times**
  (`ep_rew_mean` understated annealing; `ep_len_mean` suggested gamma 0.997 was
  neutral when it was worth +1,823; `explained_variance` looked healthiest on
  the arm that scored worst). Only greedy evaluation decides.
- `ep_rew_mean` is not comparable across runs once rewards are normalised.
- To compare two arms, use the standard error of the difference,
  `sqrt(SE1^2 + SE2^2)`. Below ~2 SE, treat them as indistinguishable.

## Results

| agent | mean score | median tile | 2048 | 4096 |
|---|---|---|---|---|
| unmasked PPO (before masking existed) | 54 | 8 | - | - |
| random over legal moves | 1,149 | 128 | - | - |
| behaviour cloning from human games | 2,657 | 256 | - | - |
| masked PPO, 1M steps, from BC weights | 1,815 | 128 | - | - |
| masked PPO, 1M steps, tabula rasa | 3,914 | 256 | - | - |
| masked PPO, 10M, constant LR | 6,583 +/- 108 (1000 games) | 512 | - | - |
| masked PPO, 10M, annealed LR | 7,569 +/- 250 | 512 | 2/300 | - |
| + reward normalisation + value head | 13,055 +/- 279 | 1024 | 19/300 | - |
| + reward norm + value head + gamma 0.997 | 14,878 +/- 410 | 1024 | 51/300 | - |
| + reward normalisation only | 15,241 +/- 385 | 1024 | 54/300 | - |
| **+ reward norm + gamma 0.997 (best)** | **16,914 +/- 429** | **1024** | **82/300** | **1/300** |
| + reward norm + gamma 0.999 | 12,373 +/- 312 | 1024 | 16/300 | - |

Best known configuration: masking on, LR annealed, rewards normalised,
gamma 0.997, no value-head hidden layer, no tile cap. These are all defaults
in `ppo_train.py` as of #34, except `--n-steps 256` (see open questions).

For scale, building tile 2^k from 2s scores roughly (k-1)*2^k, so 2048 is
~20,000 points, 4096 ~45,000 and 8192 ~98,304. Human demonstrators in the
training CSVs have a median highest tile of 1024 and reach 2048 in ~45% of
games, so the agent matches their median tile but not their consistency.

## What helped

| change | effect | significance |
|---|---|---|
| **Action masking** | transformed | below random -> 3,914 at 1M steps |
| **Reward normalisation** | +5,485 over annealed baseline | 14.7 SE |
| **gamma 0.99 -> 0.997** | +1,673 | 2.9 SE |
| **Annealed learning rate** | +1,070 | 6.2 SE (1000 games/arm) |

**Action masking** was decisive and everything else builds on it. An illegal
move ends the episode, so before masking the agent died within ~13 moves and
scored *below random*. Masking alone lifted existing checkpoints ~50x.

**Reward normalisation** matters because reward is raw score gained: one merge
can pay thousands and returns reach tens of thousands. Unnormalised,
`value_loss` sat at 1.3e4 and rose to 4.6e4 while `explained_variance` peaked
at 0.77 and fell to 0.59. With `VecNormalize(norm_obs=False, norm_reward=True)`
`value_loss` starts near 0.2 and `explained_variance` holds around 0.95.
Observations are one-hot and deliberately left unnormalised.

**gamma 0.997** gives an effective horizon of ~333 moves where 0.99 gives
~100, against games that run ~955 moves.

Annealing's +1,070 was 6.2 SE over 1000 games per arm but only 1.8 SE on the
first 300 - a good example of why 300 is a floor, not a comfortable margin.

## Measured negative or neutral

- **Value-head hidden layer** (`--vf-hidden 256`): 13,055 vs 15,241 without it,
  a **4.6 SE regression** despite adding 262k parameters. The value head shares
  the trunk, so a stronger value signal appears to pull features away from what
  the policy needs. Do not re-run without changing something structural.
- **gamma 0.999**: 12,373 vs 16,914 at 0.997, an **8.6 SE regression**, and
  games got *shorter* (743 vs 955 moves). 0.997 is near an optimum rather than
  on a slope. 0.995 and 0.998 are untried but the gain looks small.
- **BC warm start**: PPO initialised from `bc_pretrained.zip` rose to ~4,230 by
  328k steps then collapsed to 1,870 by 1M - worse than BC alone (2,657).
  Tabula rasa beats it outright. Suspected cause: BC starts confident (entropy
  0.517 against ln4 = 1.386 for uniform), leaving PPO no exploration. Untried:
  higher `ent_coef`, or a KL penalty against the BC policy.
- **Numpy-vectorised action mask**: 11.52 us against 7.17 us for the original
  pure-Python version. The arrays are too small for vectorisation to pay.
- **BC's ~80% accuracy ceiling is not label noise.** Only 0.1% of raw rows
  (0.5% augmented) carry conflicting labels, so the achievable ceiling is
  ~99.8%. The real cause is that 99.3% of boards are unique: it is effectively
  a one-shot-example dataset.

## Known defects that invalidated earlier results

- **`torch.compile` silently discarded every trained weight** (fixed in #28).
  `model.policy = torch.compile(policy)` prefixed state-dict keys with
  `_orig_mod.`; SB3 saved them verbatim and dropped them on load, so every
  checkpoint loaded as its seeded initialisation. Symptoms: entropy exactly
  1.3863 (ln 4) and a score near 632 regardless of training length. Any
  checkpoint saved before 2026-12-26 is suspect. This produced two confident
  but wrong conclusions before it was found.
- **BatchNorm in training mode corrupts evaluation.** Calling into the policy
  directly (`get_distribution`, `evaluate_actions`) rather than through
  `predict` runs BatchNorm in training mode and updates its running statistics,
  changing the model mid-measurement. Worth ~170 points of drift.
  `evaluate.py` forces `set_training_mode(False)` for this reason.

## Performance

`action_mask()` was rewritten from four trial `move()` calls to a single O(16)
scan (#29): **7.17 us -> 1.19 us**, 6x. That is 40.7% -> 11.4% of pure-env
rollout time, but only 1.71% -> 0.36% of training wall time, which is dominated
by the network. Rollout throughput rose 44,228 -> 60,220 steps/s. Verified
against the old implementation on 120,449 boards with no mismatches.

The network is 310,405 parameters, 98.3% of them in the feature extractor.
`--filters 128` costs only ~11% throughput (1,451 -> 1,286 fps), so capacity
is affordable if it turns out to be the constraint.

## Open questions

- **GroupNorm instead of BatchNorm.** SB3 collects rollouts with
  `set_training_mode(False)` (running statistics) and computes the update with
  `set_training_mode(True)` (batch statistics), so the policy that generated
  the data is not the function being optimised. Measured on a trained model
  over 256 real observations, changing nothing but the mode: mean KL 0.085,
  importance ratio on the greedy action ranging 0.32 to 1.64, and **63% of
  samples already outside PPO's 0.2 clip range before any gradient step**,
  where the ratio should be exactly 1.0. That probe used greedy-play states
  while the running statistics were fitted to sampled rollouts, so it likely
  overstates the effect: `approx_kl` during training reads 0.008-0.017.
  GroupNorm is batch-independent and identical in both modes.
- **`--n-steps`.** Every result above used 256, but the default is 2048. The
  default has never been tested in this configuration.
- **Strategy quality.** The agent keeps its largest tile in a corner far less
  often than people do, yet scores better than the policy cloned from them:

  | | max tile in corner | on an edge | ordered pairs |
  |---|---|---|---|
  | human demonstrators | 89.8% | 99.6% | 83.7% |
  | behaviour cloning | 38.4% | 89.5% | 75.5% |
  | masked PPO 10M annealed | 34.0% | 99.4% | 77.0% |

  The reward pays for merges, not for building a large tile, which may be why
  corner discipline never emerges. A shaping term or a different objective is
  untested.
- **Other algorithms.** PPO, A2C, TRPO, DQN, QRDQN all construct and train on
  this env with `CnnPolicy`; RecurrentPPO needs `CnnLstmPolicy`. Only
  MaskablePPO's `predict` accepts `action_masks`, so anything else needs its
  own masking story. None has been trained to completion.
