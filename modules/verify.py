"""Validate frozen research artifacts and optionally execute both notebooks without a model."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from .analysis import load_study, prepare_notebook_study
from .metrics import evaluate_document_question, exact_loo


def _assert_close(actual: Any, expected: Any) -> None:
    """Compare nested metric records, retaining undefined values and exact keys."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_close(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            _assert_close(left, right)
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-10)
    else:
        assert actual == expected


def verify_saved(root: str | Path = ".") -> dict[str, int]:
    """Check input/result hashes, stored metrics and an independent Shapley oracle."""
    root = Path(root).resolve()
    provenance = json.loads((root / "data/artifacts.json").read_text(encoding="utf-8"))
    for name, digest in provenance["sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
    study = load_study(root)
    robust, _ = prepare_notebook_study(root)
    for record in study["docs"]:
        q = study["byq"][record["question_id"]]
        computed = evaluate_document_question(
            {
                int(mask): value["sum_logprob"]
                for mask, value in record["values"].items()
            },
            record["doc_ids"],
            record["loo"],
            record["shapley"],
            record["sources"],
            q["supporting_doc_ids"],
            record["token_count"],
        )
        _assert_close(computed, record["metrics"])
    for record in study["docs"] + robust["robustness_contexts"]:
        values = {
            int(mask): value["sum_logprob"] if isinstance(value, dict) else value
            for mask, value in record["values"].items()
        }
        ids = record["doc_ids"]
        _assert_close(exact_loo(values, ids), record["loo"])
        contributions = {doc: [] for doc in ids}
        for order in itertools.permutations(range(len(ids))):
            mask = 0
            for index in order:
                next_mask = mask | (1 << index)
                contributions[ids[index]].append(values[next_mask] - values[mask])
                mask = next_mask
        for doc, terms in contributions.items():
            assert math.isclose(
                math.fsum(terms) / len(terms), record["shapley"][doc], abs_tol=1e-8
            )
    assert "torch" not in sys.modules and "transformers" not in sys.modules
    return {
        "questions": len(study["sample"]),
        "interventions": len(study["facts"]),
        "answer_effects": len(study["fact_effects"]),
        "robustness_contexts": len(robust["robustness_contexts"]),
    }


def execute_notebooks(root: str | Path = ".") -> dict[str, int]:
    """Execute in an isolated copy using this Python interpreter; retain published outputs."""
    import nbformat
    from jupyter_client import KernelManager
    from nbclient import NotebookClient

    root = Path(root).resolve()
    figures = {}
    with tempfile.TemporaryDirectory(prefix="xai-notebooks-") as temporary:
        work = Path(temporary)
        for name in ("modules", "data", "results", "notebooks"):
            shutil.copytree(
                root / name,
                work / name,
                ignore=shutil.ignore_patterns(
                    "__pycache__", ".cache", "records", "reproduced"
                ),
            )
        kernel_env = dict(os.environ)
        for variable, name in [
            ("MPLCONFIGDIR", "matplotlib"),
            ("IPYTHONDIR", "ipython"),
            ("JUPYTER_RUNTIME_DIR", "jupyter"),
        ]:
            directory = work / name
            directory.mkdir()
            kernel_env[variable] = str(directory)
        for path in sorted((work / "notebooks").glob("*.ipynb")):
            notebook = nbformat.read(path, as_version=4)
            notebook.cells.append(
                nbformat.v4.new_code_cell(
                    "import sys\nassert 'torch' not in sys.modules\nassert 'transformers' not in sys.modules"
                )
            )
            manager = KernelManager(kernel_name="python3")
            manager.kernel_spec.argv = [
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ]
            NotebookClient(
                notebook,
                km=manager,
                timeout=180,
                resources={"metadata": {"path": str(work)}},
            ).execute(env=kernel_env, cleanup_kc=True)
            assert not any(
                output.output_type == "error"
                for cell in notebook.cells
                for output in cell.get("outputs", [])
            )
            figures[path.name] = sum(
                "image/png" in output.get("data", {})
                for cell in notebook.cells
                for output in cell.get("outputs", [])
            )
    return figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--notebooks",
        action="store_true",
        help="Execute both notebooks in a temporary copy",
    )
    args = parser.parse_args()
    report: dict[str, Any] = verify_saved(args.root)
    if args.notebooks:
        report["figures"] = execute_notebooks(args.root)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
