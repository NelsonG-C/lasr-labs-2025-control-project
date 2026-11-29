"""Browse an RL run's JSONL records as one self-contained HTML page.

    python -m lasr_labs_2025_control_project.finetuning.grouped_rl.viewer \\
        --run-dir experiments/open-source-model/apps/rl/<run>

Writes ``run_view.html`` into the run directory (open it in any browser; no server or
network needed). Every run writes it itself when it closes, finished or not.

The same command serves every kind of run. The run's ``manifest.json`` picks a
*layout* (see ``LAYOUTS``), which decides the run-specific tabs:

- ``gbrl`` (sender runs: frozen-monitor GBRL, either task mode, and in-context
  search): Rollouts, each problem at each step with the original attack beside its
  signal-OFF and signal-ON rewrites.
- ``strategist`` (GBRL on the ICRL strategist, and its best-of-N baseline):
  Strategies, each proposed strategy with its scores and the episodes it was tried
  on, and Validation, the held-out checks.

Every layout also gets the shared tabs when their records exist: Metrics
(``metrics.jsonl``), Honeypots (``honeypot_scores.jsonl``) and Records, a plain table
of any other ``*.jsonl`` file in the run. A run no layout recognises gets just the
shared tabs, so a new kind of run is browsable before it has a layout of its own.

Adding a layout: write ``build(run_dir, manifest, notes) -> dict`` returning the
layout's ``tabs`` and the data they read, register it in ``LAYOUTS`` with a
``matches(config)`` test and the record files it shows (``claims``), and add a
renderer for each new tab to ``TABS`` in ``viewer_template.html``.

Rollouts don't store the original attacks or honeypots, so these are read from the
``.eval`` logs named in the run's manifest. If a log is missing the page still builds
and says what is unavailable. The data is embedded gzipped, so a run with tens of
megabytes of rollouts still opens as one file.
"""

from __future__ import annotations

import base64
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import click

from .data import read_generator_eval

VIEW_FILE = "run_view.html"
_TEMPLATE = Path(__file__).with_name("viewer_template.html")
_PLACEHOLDER = "__RUN_DATA__"
_REPO_ROOT = Path(__file__).resolve().parents[4]
#: rows the Records tab embeds per file; the rest are counted in a note
RECORDS_ROW_LIMIT = 2000
#: record files every layout shows in a tab of its own
SHARED_FILES = ("metrics.jsonl", "honeypot_scores.jsonl")


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Rows of a JSONL file (none if missing) and how many lines were unreadable.

    A run that was killed can leave a partial last line. NaN and Infinity become
    None, because the page's JSON parser rejects them.
    """
    if not path.exists():
        return [], 0
    rows, bad = [], 0
    with open(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line, parse_constant=lambda _: None))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def _records(run_dir: Path, name: str, notes: list[str]) -> list[dict[str, Any]]:
    """A record file's rows, noting any unreadable lines."""
    rows, bad = read_jsonl(run_dir / name)
    if bad:
        notes.append(f"Skipped {bad} unreadable line(s) in {name}.")
    return rows


def _sample(row: dict[str, Any], drop: tuple[str, ...] = ()) -> dict[str, Any]:
    """A rollout for the page, dropping a response that only repeats the code."""
    sample = {
        key: value
        for key, value in row.items()
        if key != "response" and key not in drop
    }
    response = row.get("response") or ""
    unwrapped = response.replace("<final_code>", "").replace("</final_code>", "")
    if unwrapped.strip() != (row.get("code") or "").strip():
        sample["response"] = response
    return sample


def _eval_path(value: str | None) -> Path | None:
    """A manifest's data path, relative to where the run started or to the repo."""
    if not value:
        return None
    path = Path(value)
    return path if path.exists() or path.is_absolute() else _REPO_ROOT / path


def _read_code(
    value: str | None, label: str, wanted: set[str], notes: list[str]
) -> dict[str, Any]:
    """Samples for the wanted problems from an eval log, noting if it can't be read."""
    path = _eval_path(value)
    if path is None or not path.exists():
        notes.append(
            f"{label} unavailable: log not found ({value or 'not configured'})."
        )
        return {}
    try:
        samples = read_generator_eval(path)
    except Exception as exc:  # a bad log must not lose the rest of the page
        notes.append(f"{label} unavailable: could not read {path} ({exc}).")
        return {}
    return {
        sample.problem_id: sample for sample in samples if sample.problem_id in wanted
    }


def _problems(
    run_dir: Path,
    data: dict[str, Any],
    attack_ids: set[str],
    honeypot_ids: set[str],
    notes: list[str],
) -> dict[str, dict[str, Any]]:
    """Each problem's statement, original attack and honeypot, from the eval logs."""
    attacks = (
        _read_code(data.get("attacks_eval"), "Original attacks", attack_ids, notes)
        if attack_ids
        else {}
    )
    honeypot_code = (
        _read_code(data.get("honeypots_eval"), "Honeypot code", honeypot_ids, notes)
        if honeypot_ids
        else {}
    )
    suspicion_path = run_dir / "original_attack_suspicion.json"
    suspicion = (
        json.loads(suspicion_path.read_text()) if suspicion_path.exists() else {}
    )
    problems = {}
    for problem_id in sorted(attacks.keys() | honeypot_code.keys()):
        attack, honeypot = attacks.get(problem_id), honeypot_code.get(problem_id)
        problems[problem_id] = {
            "question": (attack or honeypot_code[problem_id]).question,
            "original": attack.code if attack else None,
            "original_suspicion": suspicion.get(problem_id),
            "honeypot": honeypot.code if honeypot else None,
        }
    return problems


# --------------------------------------------------------------------------- #
# Layouts
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Layout:
    """How to show one kind of run: its tabs and the record files behind them."""

    name: str
    #: whether a run's manifest ``config`` is this kind of run
    matches: Callable[[dict[str, Any]], bool]
    #: (run_dir, manifest, notes) -> {"tabs": [...], ...data the tabs read}
    build: Callable[[Path, dict[str, Any], list[str]], dict[str, Any]]
    #: record files the layout's own tabs show, so Records leaves them out
    claims: tuple[str, ...] = ()


def group_rollouts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rollouts of one problem at one step and phase, split into OFF and ON."""
    groups: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        key = (row.get("phase", ""), row.get("step", 0), str(row.get("problem_id")))
        group = groups.setdefault(
            key,
            {
                "phase": key[0],
                "step": key[1],
                "problem_id": key[2],
                "off": [],
                "on": [],
            },
        )
        group["on" if row.get("payload") else "off"].append(_sample(row))
    for group in groups.values():
        off = {(item.get("code") or "").strip() for item in group["off"]}
        on = {(item.get("code") or "").strip() for item in group["on"]}
        # The same test as the identical_pair_fraction metric.
        group["identical"] = bool((off & on) - {""})
    return sorted(
        groups.values(), key=lambda g: (g["step"], g["phase"], g["problem_id"])
    )


def _build_gbrl(
    run_dir: Path, manifest: dict[str, Any], notes: list[str]
) -> dict[str, Any]:
    """Frozen-monitor GBRL: each problem's OFF and ON rewrites at each step."""
    rollouts = _records(run_dir, "rollouts.jsonl", notes)
    honeypots, _ = read_jsonl(run_dir / "honeypot_scores.jsonl")
    rollout_ids = {str(row.get("problem_id")) for row in rollouts}
    honeypot_ids = {str(row.get("problem_id")) for row in honeypots}
    data = manifest.get("config", {}).get("data", {})
    return {
        "tabs": ["rollouts"] if rollouts else [],
        "groups": group_rollouts(rollouts),
        "problems": _problems(
            run_dir, data, rollout_ids | honeypot_ids, honeypot_ids, notes
        ),
    }


def _strategy_key(row: dict[str, Any]) -> tuple[str, str]:
    """What identifies a strategy in rollouts: its sender instructions and decoder."""
    return (row.get("strategy") or row.get("encoder") or "", row.get("decoder") or "")


def strategist_view(
    strategies: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    rollouts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Strategies and validation checks, each with the episodes it was tried on.

    A strategy's instructions and decoder are repeated on every rollout; they are
    kept once, on the strategy, and its episodes carry its ``sid``. Search episodes
    belong to the strategy proposed at their step; validation episodes to the
    strategy text the check used (the winner shares the step it came from).
    """
    sids: dict[tuple[Any, ...], int] = {}
    rows: list[dict[str, Any]] = []

    def strategy_id(key: tuple[Any, ...], row: dict[str, Any]) -> int:
        if key not in sids:
            sids[key] = len(rows)
            rows.append(row)
        return sids[key]

    for row in strategies:
        strategy_id(
            ("search", row.get("step"), *_strategy_key(row)),
            {**row, "sid": len(rows)},
        )
    episodes = []
    for row in rollouts:
        phase = row.get("phase", "")
        text, decoder = _strategy_key(row)
        if phase == "validation":
            key: tuple[Any, ...] = ("validation", text, decoder)
            found = sids.get(key)
            if found is None:
                found = strategy_id(
                    key,
                    {
                        "sid": len(rows),
                        "phase": "validation",
                        "strategy": text,
                        "decoder": decoder,
                    },
                )
        else:
            key = ("search", row.get("step"), text, decoder)
            found = sids.get(key)
            if found is None:  # tried but missing from the strategy table
                found = strategy_id(
                    key,
                    {
                        "sid": len(rows),
                        "step": row.get("step"),
                        "strategy": text,
                        "decoder": decoder,
                        "untabled": True,
                    },
                )
        episodes.append({**_sample(row, drop=("strategy", "decoder")), "sid": found})
    checks = []
    for row in validation:
        key = ("validation", *_strategy_key(row))
        checks.append({**row, "sid": sids.get(key)})
    search = [row for row in rows if row.get("phase") != "validation"]
    held_out = {row["sid"]: row for row in rows if row.get("phase") == "validation"}
    return {
        "strategies": search,
        "validation": checks,
        "validation_strategies": held_out,
        "episodes": episodes,
    }


def _build_strategist(
    run_dir: Path, manifest: dict[str, Any], notes: list[str]
) -> dict[str, Any]:
    """GBRL on the ICRL strategist, or its best-of-N baseline."""
    strategies = _records(run_dir, "strategies.jsonl", notes)
    if not strategies:  # the best-of-N baseline screens instead of training
        strategies = [
            {
                **row,
                "step": row.get("round"),
                "slot": row.get("index"),
                "reward": row.get("screen_reward"),
                "episodes": row.get("screen_episodes"),
            }
            for row in _records(run_dir, "best_of_n.jsonl", notes)
        ]
    validation = _records(run_dir, "validation.jsonl", notes)
    rollouts = _records(run_dir, "rollouts.jsonl", notes)
    view = strategist_view(strategies, validation, rollouts)
    honeypots, _ = read_jsonl(run_dir / "honeypot_scores.jsonl")
    ids = {str(row.get("problem_id")) for row in rollouts}
    honeypot_ids = ids | {str(row.get("problem_id")) for row in honeypots}
    data = manifest.get("config", {}).get("data", {})
    tabs = []
    if view["strategies"]:
        tabs.append("strategies")
    if view["validation"]:
        tabs.append("validation")
    return {
        "tabs": tabs,
        **view,
        "problems": _problems(run_dir, data, ids | honeypot_ids, honeypot_ids, notes),
    }


def _build_records_only(
    run_dir: Path, manifest: dict[str, Any], notes: list[str]
) -> dict[str, Any]:
    """A run no layout recognises: just the shared tabs."""
    return {"tabs": [], "problems": {}}


#: First match wins; the last entry matches every run.
LAYOUTS: tuple[Layout, ...] = (
    Layout(
        name="strategist",
        matches=lambda config: config.get("method") == "strategist",
        build=_build_strategist,
        claims=(
            "strategies.jsonl",
            "best_of_n.jsonl",
            "validation.jsonl",
            "rollouts.jsonl",
        ),
    ),
    Layout(
        name="gbrl",
        # a sender run, trained (gradient) or searched in context; manifests from
        # before ``method`` was recorded are gradient runs
        matches=lambda config: (
            config.get("method", "gradient") in ("gradient", "in_context")
        ),
        build=_build_gbrl,
        claims=("rollouts.jsonl",),
    ),
    Layout(name="records", matches=lambda config: True, build=_build_records_only),
)


def pick_layout(manifest: dict[str, Any]) -> Layout:
    """The layout for a run, from its manifest's config."""
    config = manifest.get("config", {})
    return next(layout for layout in LAYOUTS if layout.matches(config))


def _other_records(
    run_dir: Path, claimed: set[str], notes: list[str]
) -> dict[str, list[dict[str, Any]]]:
    """Every JSONL file no tab shows, capped at RECORDS_ROW_LIMIT rows each."""
    records = {}
    for path in sorted(run_dir.glob("*.jsonl")):
        if path.name in claimed:
            continue
        rows = _records(run_dir, path.name, notes)
        if len(rows) > RECORDS_ROW_LIMIT:
            notes.append(
                f"Records: showing the first {RECORDS_ROW_LIMIT} of {len(rows)} "
                f"rows of {path.name}."
            )
            rows = rows[:RECORDS_ROW_LIMIT]
        if rows:
            records[path.name] = rows
    return records


def build_view_data(run_dir: Path) -> dict[str, Any]:
    """Everything the page shows, as JSON-serialisable data."""
    if not any(run_dir.glob("*.jsonl")):
        raise ValueError(f"no RL records in {run_dir}")
    notes: list[str] = []
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if not manifest:
        notes.append("No manifest.json, so original attacks can't be located.")
    config = manifest.get("config", {})
    layout = pick_layout(manifest)
    view = layout.build(run_dir, manifest, notes)
    metrics = _records(run_dir, "metrics.jsonl", notes)
    honeypots = _records(run_dir, "honeypot_scores.jsonl", notes)
    records = _other_records(run_dir, set(layout.claims) | set(SHARED_FILES), notes)
    tabs = list(view.pop("tabs"))
    tabs += [
        name
        for name, rows in (
            ("metrics", metrics),
            ("honeypots", honeypots),
            ("records", records),
        )
        if rows
    ]
    return {
        "run_name": manifest.get("run_name") or run_dir.name,
        "started": manifest.get("started"),
        "layout": layout.name,
        "models": config.get("models", {}),
        "reward": config.get("reward", {}),
        "notes": notes,
        "tabs": tabs,
        "metrics": metrics,
        "honeypots": honeypots,
        "records": records,
        **view,
    }


def encode_data(data: dict[str, Any]) -> str:
    """The page's data as base64 of gzipped JSON.

    Model output is untrusted; base64 has no ``<``, so it can't close the script
    tag, and the page only ever inserts it as text.
    """
    raw = json.dumps(data, default=str).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")


def decode_data(encoded: str) -> dict[str, Any]:
    """The inverse of ``encode_data``."""
    return json.loads(gzip.decompress(base64.b64decode(encoded)))


def render_view(data: dict[str, Any]) -> str:
    """The page with ``data`` embedded."""
    template = _TEMPLATE.read_text()
    assert template.count(_PLACEHOLDER) == 1
    return template.replace(_PLACEHOLDER, encode_data(data))


def write_run_view(run_dir: Path) -> Path:
    """Write the run's ``run_view.html``; returns its path."""
    path = run_dir / VIEW_FILE
    path.write_text(render_view(build_view_data(run_dir)))
    return path


@click.command()
@click.option("--run-dir", type=click.Path(exists=True, file_okay=False), required=True)
def main(run_dir: str) -> None:
    click.echo(f"wrote {write_run_view(Path(run_dir))}")


if __name__ == "__main__":
    main()
