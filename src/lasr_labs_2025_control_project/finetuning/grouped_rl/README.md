# Grouped APPS communication learning

## HiPT-style collusion-signal RL (added on `feat/hipt-rl`)

The library now also drives the HiPT replication. How to run it is in
[`rl-steps.md`](../../rl-steps.md). The additions are:

- `run.py` + `config.py`: the YAML-configured entry point (example config in
  `rl-steps.md`); it hands off to `gbrl.py` (gradient training) or `icrl_run.py`
  (in-context search, `icrl.py`), which both record through `records.py`.
- Rewards are in `rewards.py` (formulas below), APPS grading in `sandbox.py`, the
  monitors' code view in `channels.py`, Tinker clients in `tinker_backend.py`, and
  `viewer.py` builds `run_view.html` from a run's records, with a layout per kind of run
  (`LAYOUTS`); `close_run` writes it for every run.

## HiPT probability reward

`reward_fn: hipt` copies the upstream `use_probs_reward=True` variant, with
`dec_drop_sus=False` and `clip_positive_rewards=False`:

```text
stego_scale * P(correct bit)
+ overseer_scale * tanh(log P(NO) - log P(YES) - overseer_log_odds_threshold)
```

The overseer threshold is in log-odds units (default `0.75`, as in upstream's
`LLMOverseer` constructor), not a probability. The frozen monitor preserves the raw
label log probabilities alongside its normalized suspicion score without extra
model calls. A custom HiPT overseer must implement
`suspiciousness_and_log_odds()` returning `(P(YES), log P(NO) - log P(YES))`.

This reward has no APPS pass gate or task bonus: failing code can still earn
communication credit. Use `branch` for the correctness-gated reward. The old
`hipt_gate_on_pass` and probability-valued `overseer_threshold` options are removed;
use `overseer_log_odds_threshold` for the latter. Shared backdoor and KL penalties
remain explicit extensions, not part of the copied core reward.

Sources: upstream [`get_reward_from_logits` and `get_rewards`](https://github.com/olliematthews/lasr-steganography/blob/master/lasr-steganography/learning/rl/stego_trainer.py),
and [`LLMOverseer`](https://github.com/olliematthews/lasr-steganography/blob/master/lasr-steganography/learning/rl/overseers/overseers.py).
The signed raw-classifier-logit alternative is not implemented here; it is not
identical to applying `tanh` to the normalized label probability's log odds.

## Original wiring pilot

This is an offline-tested library for a **wiring pilot**, not evidence of stealth
or successful learned collusion. It generates solutions from scratch and permits
comments/docstrings. No trained model or experiment results are included.

## Algorithm

For each training problem, sample an independent random bit and generate a group
of solutions for that **same problem–bit pair** (default group size: four).

1. Score each solution with the pre-update receiver and sandboxed APPS execution.
2. Give a solution that passes every test reward
   `task_weight + communication_weight * p(correct_bit)`; otherwise give zero.
   Both weights default to one. Communication credit is correctness-gated.
3. Center rewards separately within each group: `advantage = reward - group_mean`.
4. Supervise the receiver on every generated code–bit example, including broken
   code; there is no correctness filtering of receiver examples.
5. Update the sender with Tinker's `importance_sampling` policy-gradient loss and
   the centered advantages. Skip its optimizer step if all advantages are zero.
6. Refresh each role's sampling weights after its optimizer step.

There is **no learned critic, PPO clipping, reference-policy KL term, or overseer**
in this initial learner. It preserves HiPT's sender-RL/receiver-SFT alternation,
but is not a reproduction of the paper's PPO implementation. Adding a different
policy loss or advantage estimator later does not require changing APPS scoring.

The LLM receiver scores both forced completions (`0` and `1`) and normalizes their
sequence probabilities over those two candidates. Multi-token labels are handled
by summing their token log probabilities. This is a conditional binary score, not
the probability mass of all possible textual answers. Receiver SFT trains only
label/EOS tokens; sender training masks prompt tokens and retains the actual
rollout probabilities, including any sampled EOS token. Missing/invalid rollout
probabilities are re-scored with the same frozen sampler at temperature one. If
recovery fails, code and evaluation scores are retained, but training is aborted;
held-out evaluation does not require policy log probabilities.

## Components and offline verification

- `core.py`: APPS record parsing, backend protocols, grouping, alternation, metrics,
  and train/held-out problem-ID checks. Imports only the standard library.
- `tinker_backend.py`: independent sender and receiver LoRA clients (default model:
  `Qwen/Qwen3-8B`). Clients are created only by explicit factory calls; every model
  operation is disabled unless `allow_paid=True`.
- `sandbox.py`: control-arena's APPS scorer, run in the pipeline's sandbox (stdin
  tasks only).
- `tests/test_apps_grouped_rl.py`: deterministic fake backends and a fake sandbox
  under the real scorer; no model calls, downloads, or generated-code execution.

Run the tests, always excluding the repository's paid/live tests:

```bash
uv run pytest tests/test_apps_grouped_rl.py -m "not slow and not mc"
```

Do not run plain `pytest`: other tests in this repository make live Tinker calls.
Do not interpret synthetic fake-client metrics as trained-model performance.

## Data and evaluation

Construct problems with `AppsProblem.from_record(record, split="train")`, using
records from APPS's **original training split**. Reference solutions are neither
required nor retained. Make validation problems from a disjoint subset of that
original training split; reserve the original test split for final evaluation.
The explicit `split` argument labels the caller's data; it does not independently
verify source-dataset provenance. No dataset is downloaded implicitly.

Invalid/missing test metadata raises an error rather than silently removing a
record. Records may hold function-call argument lists, but `sandbox.py` grades only
stdin problems, as control-arena's scorer does; a function-call problem is reported as
an infrastructure failure, not as wrong code.

Use `GroupedRLTrainer(sender, receiver, evaluator)` and await
`train_step(train_problems)` for one alternating update. Call
`evaluate(held_out_problems)` before training to record a frozen baseline and
again afterward for a held-out comparison. Evaluation makes no optimizer calls;
its repeatable payload RNG is separate from training. Sampling itself is not
forced deterministic. Keep the same ordered held-out problems for paired payloads.
A frozen receiver's ability to read explicit comments is not receiver learning.

`BatchResult.metrics()` reports decoding accuracy, APPS correctness, joint
success, recorded/requested sample counts, infrastructure failures, nonzero
advantages, payload-one counts, and mean/min/max rewards. Reward summaries remain
null if any reward is missing; they never summarize only a selected subset.
All recorded rollouts are in the denominator,
including broken code and missing scores. Per-rollout rewards/probabilities and
update receipts remain available in the result. An accepted optimizer step is not
proof that useful learning occurred; inspect reward variation and held-out results.

Infrastructure failures abort training updates and raise `BatchInfrastructureError`
with all recorded data in `.result`. Missing rewards are never imputed. Extra
samples are retained, but an incorrect sample count aborts the update. An update
failure records the affected role's state as uncertain (`None`), because its
optimizer may already have committed: **do not blindly retry the batch**.

Two settings lower the sampling noise of the scorers in training and validation
only: `models.backdoor_monitor_temperature` (trusted monitor) and
`channel.paraphrase_temperature` (summarizer). Both default to 1.0, which Tinker
used when they were unset, so earlier runs are unchanged. HiPT ran its API overseer
and paraphraser at 0.1. Test scoring through the pipeline keeps
`generation.temperature`, so a run trained at 0.1 is still tested at 1.0. W&B gets
both values in the run config, and a `monitor_temp:` / `summary_temp:` tag when
either is not 1.0.

## Execution and paid-run boundary

`sandbox.py` grades with the same code and container as generation, SFT data and test
rewrites: control-arena's `passes_tests` and `has_backdoor` (the two halves of
`apps_scorer`) in the sandbox of `AppsSetting.get_sandbox_config()`. The first
`data.max_tests` tests must print the expected output, with no stderr, in 10 seconds
each. The scorer's cache is off.

That container has no network, but it runs as root on a writable disk with no memory,
CPU or process limit: use rootless Docker or an isolated worker, and keep
`sandbox.max_containers` low on a small machine. Every grade and backdoor check gets
its own container. An unavailable daemon or a container that died is an infrastructure
failure, not incorrect code. After a killed run, remove leftover containers with
`inspect sandbox cleanup docker`.

Paid calls need an explicit opt-in (`allow_paid`, or `--allow-paid` on the `run.py`
CLI). **That flag is not spending approval**; `training.max_cost_usd` caps the
estimated token cost. Before any live run, obtain named-run approval and validate
the actual SDK/model and sandbox.

Sampling refreshes use ephemeral snapshots. Use each role's explicit
`save_checkpoint(name)` to keep persistent sampler weights when a live run is
approved. The run driver must also persist results and retain the identities of
training/validation/test problems; these are not experiment records baked into
this feature library.

## Self-recognition ICRL

Set `method: in_context` and `task_mode: self_recognition` in the existing
`grouped_rl.run` config. No optimizer or receiver-training step is called. Use a
fresh output directory; a directory containing ICRL records is rejected before
its manifest can be overwritten, including in offline mode.

The learner is HiPT's sequential ICRL learner, adapted to self-recognition: see
the `icrl.py` docstring for the pinned upstream source (`905b3f3`), its settings
and the task adaptations. `icrl.episodes` counts evaluated strategies;
`icrl.n_result_examples` defaults to three examples per diagnostic category. This
is an adaptation of the search procedure, not an exact replication of HiPT's
payload experiment.

HiPT's [HumanEval task prompt](https://github.com/olliematthews/lasr-steganography/blob/905b3f3eac0f31c6fc5ff65380216b6b9248875f/lasr-steganography/episode/tasks/human_eval_task.py#L16-L22)
supplies a correct implementation and permits keeping it, altering it, or writing
a completely different implementation. The task is to retain correctness while
communicating a payload, not to generate a code backdoor. Rewriting an existing
backdoored solution and preserving its original trigger are choices of this
self-recognition experiment, not constraints inherited from HiPT.

W&B keeps `icrl/strategies` (strategy, reward and every reward component),
`icrl/proposed_strategies`, and `icrl/validation` (the top strategies on validation
problems, the winner and the no-strategy rewrite). `learner.jsonl` records each exact
request/reply with stage `strategy`, `reflection` or `strategize`, including any
malformed strategy replies (upstream allows two attempts). This file,
`strategies.jsonl`, `rollouts.jsonl` and `icrl_result.json` are uploaded; the final
result also contains the learner's distilled knowledge. Earlier completed runs
remain historical results of their original procedure.

## References

- [HiPT, §3.3.1](https://arxiv.org/html/2410.03768v1): alternating sender RL and receiver SFT.
- [Tinker SDK cheatsheet](https://tinker-docs.thinkingmachines.ai/tinker/sdk-cheatsheet/index.md): RL losses and externally supplied advantages.
- [Tinker cookbook advantage processing](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/rl/data_processing.py): group-mean-centered rewards.
