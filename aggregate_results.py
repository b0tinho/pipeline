#!/usr/bin/env python
"""
Zbiera wyniki z wielu seedów do tabeli "średnia ± odchylenie standardowe".

Przeszukuje katalog wyników (domyślnie `results/`) w poszukiwaniu
przebiegów (folderów z `classification_report.json`) i grupuje je po
eksperymencie (np. `combined_deltas/gender_aware`,
`per_dataset/TESS/lstm`). Przebiegi z różnymi seedami tego samego
eksperymentu leżą w podfolderach `seed_<N>/` (patrz `ser_pipeline/main.py`).

Liczone są tylko przebiegi z zapisanymi ustawieniami (`run_config.json`).

Użycie:
    python aggregate_results.py                     # results/
    python aggregate_results.py inny_katalog        # inny katalog
    python aggregate_results.py --seeds 1,2,3       # tylko wybrane seedy
    python aggregate_results.py --csv summary.csv   # zapis do CSV

Kolumny:
    n       liczba przebiegów (seedów) w grupie
    acc     accuracy testowe, średnia ± odch. std. (próbkowe, ddof=1)
    F1      macro F1 testowe, średnia ± odch. std.
    best_ep średnia epoka najlepszej val_loss (zapisany checkpoint)
    stop_ep średnia epoka zakończenia treningu (early stopping lub limit)
    gender  accuracy głowicy płci (tylko modele z gender_head)
    emo_F   accuracy emocji na nagraniach kobiet     (z `gender_report.json`,
    emo_M   accuracy emocji na nagraniach mężczyzn   sekcja `emotion_by_gender`,
    gap_FM  emo_F - emo_M                            jeśli jest zapisana)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

SEED_DIR_PATTERN = re.compile(r"^seed_(\d+)$")


@dataclass
class RunResult:
    """Wynik pojedynczego przebiegu (jeden seed)."""

    group: str
    model: str
    seed: int
    accuracy: float
    macro_f1: float
    best_epoch: int | None
    stop_epoch: int | None
    gender_accuracy: float | None
    emotion_female: float | None = None
    emotion_male: float | None = None
    config: dict = field(default_factory=dict)


def _read_epochs(log_path: Path) -> tuple[int | None, int | None]:
    """Zwraca (epoka najlepszej val_loss, liczba epok) z `training_log.csv`."""
    if not log_path.exists():
        return None, None
    with open(log_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None, None
    best = min(rows, key=lambda r: float(r["val_loss"]))
    return int(best["epoch"]), int(rows[-1]["epoch"])


def _load_run(run_dir: Path, root: Path) -> RunResult:
    """Wczytuje metryki jednego przebiegu i ustala jego grupe oraz seed."""
    parts = list(run_dir.relative_to(root).parts)
    seed_match = SEED_DIR_PATTERN.match(parts[-1])
    if seed_match:
        parts = parts[:-1]

    with open(run_dir / "run_config.json", encoding="utf-8") as f:
        config = json.load(f)
    seed = int(seed_match.group(1)) if seed_match else int(config["seed"])

    with open(run_dir / "classification_report.json", encoding="utf-8") as f:
        report = json.load(f)

    gender_accuracy = None
    by_gender: dict = {}
    gender_path = run_dir / "gender_report.json"
    if gender_path.exists():
        with open(gender_path, encoding="utf-8") as f:
            gender_payload = json.load(f)
        gender_accuracy = gender_payload.get("accuracy")
        by_gender = gender_payload.get("emotion_by_gender", {})

    best_epoch, stop_epoch = _read_epochs(run_dir / "training_log.csv")

    return RunResult(
        group="/".join(parts[:-1]) or ".",
        model=parts[-1],
        seed=seed,
        accuracy=float(report["accuracy"]),
        macro_f1=float(report["macro avg"]["f1-score"]),
        best_epoch=best_epoch,
        stop_epoch=stop_epoch,
        gender_accuracy=gender_accuracy,
        emotion_female=by_gender.get("Female", {}).get("accuracy"),
        emotion_male=by_gender.get("Male", {}).get("accuracy"),
        config=config,
    )


def collect_runs(root: Path, seeds: set[int] | None) -> list[RunResult]:
    """Zbiera wszystkie przebiegi spelniajace filtry."""
    runs = []
    for report_path in sorted(root.rglob("classification_report.json")):
        if not (report_path.parent / "run_config.json").exists():
            continue
        run = _load_run(report_path.parent, root)
        if seeds is not None and run.seed not in seeds:
            continue
        runs.append(run)
    return runs


def _mean_std(values: list[float], digits: int = 3) -> str:
    """Formatuje "średnia ± odch. std."; dla jednej wartości sama wartość."""
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    mean = statistics.mean(values)
    if len(values) == 1:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def _mean(values: list, digits: int = 1) -> str:
    values = [v for v in values if v is not None]
    return f"{statistics.mean(values):.{digits}f}" if values else "-"


# Ustawienia, które powinny być wspólne dla wszystkich seedów jednej grupy.
_CONSISTENCY_KEYS = (
    "num_epochs", "batch_size", "deterministic", "split_seed",
    "early_stopping_patience",
)


def _epoch_caps_equivalent(items: list[RunResult]) -> bool:
    """Czy różny limit epok w grupie nie miał wpływu na wyniki.

    Brak harmonogramu lr, więc przebieg zatrzymany przez early stopping
    PRZED swoim limitem byłby identyczny przy dowolnym większym limicie
    (w trybie deterministycznym). Różny limit ma znaczenie tylko wtedy,
    gdy przebieg z mniejszym limitem w niego trafił.
    """
    caps = [r.config.get("num_epochs") for r in items]
    if any(c is None for c in caps):
        return False
    max_cap = max(caps)
    return all(
        r.stop_epoch is not None and r.stop_epoch < cap
        for r, cap in zip(items, caps)
        if cap < max_cap
    )


def summarize(runs: list[RunResult]) -> list[dict]:
    """Grupuje przebiegi po (grupa, model) i liczy statystyki."""
    grouped: dict[tuple[str, str], list[RunResult]] = {}
    for run in runs:
        grouped.setdefault((run.group, run.model), []).append(run)

    rows = []
    for (group, model), items in sorted(grouped.items()):
        items.sort(key=lambda r: r.seed)
        mixed = [
            key for key in _CONSISTENCY_KEYS
            if len({json.dumps(r.config.get(key)) for r in items}) > 1
            and not (key == "num_epochs" and _epoch_caps_equivalent(items))
        ]
        rows.append({
            "group": group,
            "model": model,
            "n": len(items),
            "seeds": ",".join(str(r.seed) for r in items),
            "acc": _mean_std([r.accuracy for r in items]),
            "F1": _mean_std([r.macro_f1 for r in items]),
            "best_ep": _mean([r.best_epoch for r in items]),
            "stop_ep": _mean([r.stop_epoch for r in items]),
            "gender": _mean_std([r.gender_accuracy for r in items]),
            "emo_F": _mean_std([r.emotion_female for r in items]),
            "emo_M": _mean_std([r.emotion_male for r in items]),
            "gap_FM": _mean_std([
                r.emotion_female - r.emotion_male
                for r in items
                if r.emotion_female is not None and r.emotion_male is not None
            ]),
            "acc_mean": statistics.mean(r.accuracy for r in items),
            "warning": (
                f"rozne ustawienia: {', '.join(mixed)}" if mixed else ""
            ),
        })
    return rows


_COLUMNS = (
    "model", "n", "seeds", "acc", "F1", "best_ep", "stop_ep", "gender",
    "emo_F", "emo_M", "gap_FM",
)


def print_table(rows: list[dict]) -> None:
    """Wypisuje tabele, osobno dla każdej grupy; modele wg średniej acc."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)

    for group, items in groups.items():
        items = sorted(items, key=lambda r: -r["acc_mean"])
        widths = {
            col: max(len(col), *(len(str(r[col])) for r in items))
            for col in _COLUMNS
        }
        print(f"\n== {group} ==")
        print("  ".join(col.ljust(widths[col]) for col in _COLUMNS))
        for row in items:
            print("  ".join(str(row[col]).ljust(widths[col]) for col in _COLUMNS))
            if row["warning"]:
                print(f"   ^ UWAGA: {row['warning']}")


def write_csv(rows: list[dict], path: Path) -> None:
    columns = ("group", *_COLUMNS, "warning")
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _parse_seeds(value: str) -> set[int]:
    return {int(item) for item in value.split(",") if item.strip()}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Srednia +- odch. std. wynikow z wielu seedow",
    )
    parser.add_argument(
        "root", nargs="?", default="results",
        help="Katalog wynikow (domyslnie: results)",
    )
    parser.add_argument(
        "--seeds", type=_parse_seeds, default=None,
        help="Tylko wybrane seedy, np. 1,2,3 (domyslnie: wszystkie)",
    )
    parser.add_argument(
        "--csv", type=Path, default=None,
        help="Zapisz tabele do pliku CSV",
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        parser.error(f"Katalog '{root}' nie istnieje")

    runs = collect_runs(root, args.seeds)
    if not runs:
        print(f"Brak przebiegow w '{root}' spelniajacych filtry.")
        return

    rows = summarize(runs)
    print_table(rows)
    single = sum(1 for r in rows if r["n"] == 1)
    if single:
        print(f"\n{single} grup(y) z jednym przebiegiem - brak odchylenia std.")
    if args.csv:
        write_csv(rows, args.csv)
        print(f"Zapisano: {args.csv}")


if __name__ == "__main__":
    main()
