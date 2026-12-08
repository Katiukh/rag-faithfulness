"""Run the frozen experiments explicitly, writing to a separate results directory."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from .attribution import run_document_experiments
from .baseline import run_baseline
from .data import load_reviewed_answers, read_jsonl, write_json
from .fact_experiments import run_fact_pipeline
from .reporting import save_fact_reports
from .robustness import run_robustness


def _record_hashes(folder: Path, names: list[str]) -> None:
    """Record generated primary artifacts for later notebook validation."""
    import hashlib

    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts_sha256"] = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names
    }
    write_json(manifest_path, manifest)


def reproduce(
    root: str | Path = ".",
    output: str | Path = "results/reproduced",
    stage: str = "all",
    review: str | Path | None = None,
    runner: Any = None,
) -> None:
    """Reproduce stages in order; old human labels must match regenerated answers.

    A fresh output directory recomputes scores. Interrupted stages resume through
    their caches. Published artifacts are never used as a write destination.
    """
    root = Path(root).resolve()
    output = Path(output)
    output = output if output.is_absolute() else root / output
    output = output.resolve()
    published = (root / "results").resolve()
    if (
        output == published
        or output in published.parents
        or output in root.parents
        or output == root
    ):
        raise ValueError("Choose a separate output directory, e.g. results/reproduced")
    if any(
        output == published / scope or published / scope in output.parents
        for scope in ("baseline", "documents", "facts", "robustness")
    ):
        raise ValueError("The published experiment directories are protected")
    review_path = Path(review) if review else root / "data/answers_reviewed.csv"
    if not review_path.is_absolute():
        review_path = root / review_path
    config = root / "data/model_config.json"
    sample = root / "data/sample.jsonl"
    baseline = output / "baseline/answers.jsonl"
    if stage not in ("all", "baseline", "documents", "facts", "robustness"):
        raise ValueError(f"Unknown stage: {stage}")
    if stage != "baseline" and stage != "all" and not baseline.exists():
        raise FileNotFoundError("Run the baseline stage in this output directory first")
    if runner is None:
        from .model import ModelRunner

        runner = ModelRunner(json.loads(config.read_text(encoding="utf-8")))
    if stage in ("all", "baseline"):
        generated_review = output / "answers_to_review.csv"
        # A completed baseline can be used after interruption, without overwriting
        # the review CSV or assuming that a partial baseline covers every question.
        manifest_path = output / "baseline/manifest.json"
        if generated_review.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not manifest["all_sample_questions_complete"]:
                raise ValueError(
                    "The baseline is incomplete; use a fresh output directory"
                )
            rows = read_jsonl(baseline)
            if any(row["identity"]["runner"] != runner.identity for row in rows):
                raise ValueError("Baseline model/scoring identity mismatch")
            import hashlib

            if (
                manifest["sample_sha256"]
                != hashlib.sha256(sample.read_bytes()).hexdigest()
            ):
                raise ValueError(
                    "Baseline sample changed; use a fresh output directory"
                )
            if (
                manifest["config_sha256"]
                != hashlib.sha256(config.read_bytes()).hexdigest()
            ):
                raise ValueError(
                    "Baseline configuration changed; use a fresh output directory"
                )
        else:
            run_baseline(
                config, sample, output / "baseline", generated_review, runner=runner
            )
    if stage == "baseline":
        return
    try:
        load_reviewed_answers(review_path, read_jsonl(baseline))
    except ValueError as exc:
        raise ValueError(
            "Regenerated answers differ from the saved human review. Review "
            f"{output / 'answers_to_review.csv'} and pass it with --review."
        ) from exc
    if stage in ("all", "documents"):
        run_document_experiments(
            config, sample, baseline, review_path, output / "documents", runner=runner
        )
        _record_hashes(output / "documents", ["questions.jsonl"])
    if stage in ("all", "facts"):
        run_fact_pipeline(
            config,
            sample,
            baseline,
            review_path,
            root / "data/annotations/interventions.csv",
            output / "facts",
            runner=runner,
            shared_cache_dir=output / "documents/.cache",
        )
        from .interventions import read_annotations

        save_fact_reports(
            output / "facts",
            read_annotations(root / "data/annotations/interventions.csv"),
        )
        _record_hashes(output / "facts", ["interventions.jsonl"])
    if stage in ("all", "robustness"):
        run_robustness(root, runner=runner, results_dir=output, review_path=review_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/reproduced"))
    parser.add_argument(
        "--stage",
        choices=["all", "baseline", "documents", "facts", "robustness"],
        default="all",
    )
    parser.add_argument(
        "--review",
        type=Path,
        help="Human correctness review matching regenerated answers",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    reproduce(args.root, args.output, args.stage, args.review)


if __name__ == "__main__":
    main()
