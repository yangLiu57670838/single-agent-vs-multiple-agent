"""Generate deterministic HotpotQA subset ID files with a fixed seed.

Writes ``data/subsets/validation_50.json`` and ``validation_1000.json``.
The 50 IDs are the first 50 of the same shuffled 1,000, so the smoke set
is nested inside the report set. Both architectures must use these files.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DATASET_NAME = "hotpotqa/hotpot_qa"
DATASET_CONFIG = "distractor"
DEFAULT_SPLIT = "validation"
DEFAULT_SEED = 42
DEFAULT_SIZES = (50, 1000)
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "subsets"


def load_validation_ids(
    *,
    name: str = DATASET_NAME,
    config: str = DATASET_CONFIG,
    split: str = DEFAULT_SPLIT,
) -> list[str]:
    """Return validation example IDs in dataset order."""
    from datasets import load_dataset

    dataset = load_dataset(name, config, split=split)
    return [str(example_id) for example_id in dataset["id"]]


def sample_ids(ids: list[str], size: int, seed: int) -> list[str]:
    """Shuffle a copy of ``ids`` with ``seed`` and return the first ``size``."""
    if size > len(ids):
        raise ValueError(f"subset size {size} exceeds dataset size {len(ids)}")
    shuffled = list(ids)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:size]


def subset_payload(
    ids: list[str],
    *,
    size: int,
    seed: int,
    split: str = DEFAULT_SPLIT,
) -> dict[str, object]:
    """Build the JSON object saved for one subset."""
    return {
        "dataset": DATASET_NAME,
        "config": DATASET_CONFIG,
        "split": split,
        "seed": seed,
        "n": size,
        "ids": ids,
    }


def write_subset(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def generate_subsets(
    *,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    seed: int = DEFAULT_SEED,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    split: str = DEFAULT_SPLIT,
) -> list[Path]:
    """Sample nested subsets from one shuffle and write one JSON file per size."""
    all_ids = load_validation_ids(split=split)
    written: list[Path] = []
    for size in sizes:
        ids = sample_ids(all_ids, size, seed)
        path = output_dir / f"{split}_{size}.json"
        write_subset(path, subset_payload(ids, size=size, seed=seed, split=split))
        written.append(path)
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        help="Subset sizes to write. Default: 50 1000.",
    )
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = generate_subsets(
        sizes=tuple(args.sizes),
        seed=args.seed,
        output_dir=args.output_dir,
        split=args.split,
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
