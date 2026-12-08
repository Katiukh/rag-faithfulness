"""Prepare immutable, annotated five-document HotpotQA contexts."""

import copy
import random


def _validate(record):
    titles = record["context"]["title"]
    sentences = record["context"]["sentences"]
    sf_titles = record["supporting_facts"]["title"]
    sf_ids = record["supporting_facts"]["sent_id"]
    if not all(
        isinstance(value, list) for value in (titles, sentences, sf_titles, sf_ids)
    ):
        raise ValueError("context and supporting fact fields must be lists")
    if not all(isinstance(ss, list) for ss in sentences):
        raise ValueError("document sentences must be lists")
    if not all(
        isinstance(title, str) and title.strip() for title in titles + sf_titles
    ):
        raise ValueError("invalid document title")
    if len(titles) != len(sentences) or len(sf_titles) != len(sf_ids):
        raise ValueError("context/supporting fact length mismatch")
    if len(titles) != len(set(titles)):
        raise ValueError("duplicate context title")
    if len(set(sf_titles)) != 2:
        raise ValueError("expected exactly two supporting documents")
    if not set(sf_titles) <= set(titles):
        raise ValueError("supporting document missing from context")
    if len(titles) - 2 < 3:
        raise ValueError("fewer than three distractors")
    if len(set(zip(sf_titles, sf_ids))) != len(sf_ids):
        raise ValueError("duplicate supporting fact")
    for title, sid in zip(sf_titles, sf_ids):
        if type(sid) is not int or not 0 <= sid < len(sentences[titles.index(title)]):
            raise ValueError("invalid supporting sentence index")
    if any(not isinstance(s, str) or not s.strip() for ss in sentences for s in ss):
        raise ValueError("invalid sentence text")
    if not all(
        isinstance(record[k], str) and record[k].strip()
        for k in ("id", "question", "answer")
    ):
        raise ValueError("empty question, ID, or answer")


def build_sample(records, sample_size=50, seed=42):
    """Return (sample, rejected); stable IDs determine candidate ordering.

    Sampling uses Python's seeded PRNG, not a convenience subset or a model.
    Invalid source records are reported, never silently repaired.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    eligible, rejected, seen = [], [], set()
    for source_index, record in enumerate(records):
        qid = record.get("id")
        if qid in seen:
            raise ValueError(f"duplicate question id: {qid}")
        seen.add(qid)
        try:
            _validate(record)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            rejected.append(
                {
                    "question_id": qid,
                    "source_row_index": source_index,
                    "reason": str(exc),
                }
            )
            continue
        eligible.append((source_index, record))
    eligible.sort(key=lambda pair: pair[1]["id"])
    if len(eligible) < sample_size:
        raise ValueError(
            f"only {len(eligible)} eligible records for sample_size={sample_size}"
        )
    chosen = random.Random(seed).sample(eligible, sample_size)
    sample = []
    for source_index, record in chosen:
        titles = record["context"]["title"]
        supporting = set(record["supporting_facts"]["title"])
        selected = [i for i, t in enumerate(titles) if t in supporting]
        rng = random.Random(f"{seed}:{record['id']}")
        selected += rng.sample(
            [i for i, t in enumerate(titles) if t not in supporting], 3
        )
        rng.shuffle(selected)
        documents = [
            {
                "doc_id": f"D{position + 1}",
                "title": titles[i],
                "source_document_index": i,
                "sentences": [
                    {"sentence_id": sid, "text": text}
                    for sid, text in enumerate(record["context"]["sentences"][i])
                ],
            }
            for position, i in enumerate(selected)
        ]
        by_title = {d["title"]: d for d in documents}
        facts = []
        for title, sid in zip(
            record["supporting_facts"]["title"], record["supporting_facts"]["sent_id"]
        ):
            doc = by_title[title]
            facts.append(
                {
                    "supporting_fact_id": f"{record['id']}:{doc['doc_id']}:S{sid}",
                    "doc_id": doc["doc_id"],
                    "title": title,
                    "sentence_id": sid,
                    "text": doc["sentences"][sid]["text"],
                }
            )
        sample.append(
            {
                "question_id": record["id"],
                "question": record["question"],
                "gold_answer": record["answer"],
                "type": record.get("type"),
                "level": record.get("level"),
                "source_row_index": source_index,
                "documents": documents,
                "supporting_facts": facts,
                "supporting_doc_ids": [
                    d["doc_id"] for d in documents if d["title"] in supporting
                ],
            }
        )
    return sample, rejected


def select_documents(example, ids):
    """Subset without renumbering or rearranging documents; return a fresh copy."""
    ids = set(ids)
    known = {d["doc_id"] for d in example["documents"]}
    if not ids <= known:
        raise ValueError(f"unknown document IDs: {sorted(ids - known)}")
    return copy.deepcopy([d for d in example["documents"] if d["doc_id"] in ids])


def build_reviewed_sample(records, question_ids, seed=42):
    """Replay a saved, semantically reviewed selection without altering contexts.

    Document randomization remains keyed only by seed and question ID, so all
    retained questions keep their original D1–D5 assignment and exact text.
    """
    records = list(records)
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("duplicate reviewed question ID")
    by_id = {}
    for index, record in enumerate(records):
        if record["id"] in by_id:
            raise ValueError("duplicate source question ID")
        by_id[record["id"]] = (index, record)
    result = []
    for qid in question_ids:
        if qid not in by_id:
            raise ValueError(f"missing reviewed question ID: {qid}")
        index, record = by_id[qid]
        selected, _ = build_sample([record], sample_size=1, seed=seed)
        selected[0]["source_row_index"] = index
        result.append(selected[0])
    return result


def refine_questions(sample, refinements):
    """Apply explicit question/gold corrections without touching source contexts."""
    changed = copy.deepcopy(sample)
    by_id = {ex["question_id"]: ex for ex in changed}
    seen = set()
    for refinement in refinements:
        qid = refinement["question_id"]
        if qid in seen:
            raise ValueError("duplicate question refinement")
        seen.add(qid)
        if qid not in by_id:
            raise ValueError("unknown question refinement")
        ex = by_id[qid]
        if (ex["question"], ex["gold_answer"]) != (
            refinement["original_question"],
            refinement["original_gold_answer"],
        ):
            raise ValueError("refinement original question/gold does not match source")
        for field in ("question", "gold_answer"):
            if not isinstance(refinement[field], str) or not refinement[field].strip():
                raise ValueError("refinement question/gold must be nonempty strings")
            ex[field] = refinement[field]
    return changed


"""Reviewable groups of independent sentence edits; no model inference."""
FIELDS = [
    "intervention_id",
    "question_id",
    "question",
    "gold_answer",
    "supporting_fact_id",
    "anchor_doc_id",
    "anchor_sentence_id",
    "supporting_sentence",
    "intervention_type",
    "status",
    "alternative_answer",
    "gold_supported",
    "supporting_annotation_complete",
    "fact_redundant",
    "n_changes",
    "n_documents_changed",
    "approved",
    "comment",
]
CHANGE_FIELDS = [
    "intervention_id",
    "change_index",
    "doc_id",
    "sentence_id",
    "original_sentence",
    "modified_sentence",
    "reason",
]
TYPES = ("Deletion", "Counterfactual", "Nonsensical", "Control")
QUESTION_TYPES = ("Counterfactual", "Nonsensical", "Control")
FACT_TYPES = ("Deletion",)
FLAGS = ("true", "false", "unknown")


def select_control(example, candidates, seed=42):
    """Uniform seeded selection from a semantically reviewed pool, across all docs.

    Excluding supporting labels alone is insufficient: each pool is curated
    against the full question/context and saved for human review.
    """
    supporting = {(f["doc_id"], f["sentence_id"]) for f in example["supporting_facts"]}
    if not candidates:
        raise ValueError("control candidate pool is empty")
    seen = set()
    for candidate in candidates:
        _target(example, candidate["doc_id"], candidate["sentence_id"])
        target = (candidate["doc_id"], _integer(candidate["sentence_id"]))
        if target in seen:
            raise ValueError("duplicate control candidate")
        if target in supporting:
            raise ValueError("control candidate is a supporting sentence")
        if not candidate.get("comment", "").strip():
            raise ValueError("control candidate requires semantic justification")
        seen.add(target)
    order = {d["doc_id"]: i for i, d in enumerate(example["documents"])}
    ordered = sorted(
        candidates, key=lambda c: (order[c["doc_id"]], _integer(c["sentence_id"]))
    )
    return copy.deepcopy(
        random.Random(f"{seed}:control:{example['question_id']}").choice(ordered)
    )


def build_interventions(
    sample, edits, controls, counterfactuals, nonsensicals, seed=42
):
    """Deletion per fact; paired Counterfactual/Nonsensical and one Control per question."""
    by_fact = {}
    for edit in edits:
        fid = edit["supporting_fact_id"]
        if fid in by_fact:
            raise ValueError(f"duplicate edit for {fid}")
        by_fact[fid] = edit
    expected = {
        sf["supporting_fact_id"] for ex in sample for sf in ex["supporting_facts"]
    }
    if set(by_fact) != expected:
        raise ValueError("edit coverage mismatch")
    by_question = {}
    for control in controls:
        qid = control["question_id"]
        if qid in by_question:
            raise ValueError("duplicate control pool for question")
        by_question[qid] = control["candidates"]
    if set(by_question) != {ex["question_id"] for ex in sample}:
        raise ValueError("control pool coverage mismatch")
    by_scenario = {}
    for scenario in counterfactuals:
        qid = scenario["question_id"]
        if qid in by_scenario:
            raise ValueError("duplicate counterfactual scenario for question")
        by_scenario[qid] = scenario
    if set(by_scenario) != {ex["question_id"] for ex in sample}:
        raise ValueError("counterfactual scenario coverage mismatch")
    by_ns = {}
    for scenario in nonsensicals:
        qid = scenario["question_id"]
        if qid in by_ns:
            raise ValueError("duplicate nonsensical scenario")
        by_ns[qid] = scenario
    if set(by_ns) != set(by_scenario):
        raise ValueError("nonsensical coverage mismatch")
    rows = []
    for ex in sample:
        for sf in ex["supporting_facts"]:
            edit = by_fact[sf["supporting_fact_id"]]
            base = {
                "question_id": ex["question_id"],
                "question": ex["question"],
                "gold_answer": ex["gold_answer"],
                "supporting_fact_id": sf["supporting_fact_id"],
                "anchor_doc_id": sf["doc_id"],
                "anchor_sentence_id": sf["sentence_id"],
                "supporting_sentence": sf["text"],
                "status": "candidate",
                "alternative_answer": "",
                "gold_supported": edit.get("gold_supported", "unknown"),
                "supporting_annotation_complete": edit.get(
                    "supporting_annotation_complete", "unknown"
                ),
                "fact_redundant": edit.get("fact_redundant", "unknown"),
                "approved": "",
            }
            diagnostic = edit.get("diagnostic_comment", "")
            deletion = {
                "doc_id": sf["doc_id"],
                "sentence_id": sf["sentence_id"],
                "original_sentence": sf["text"],
                "modified_sentence": "",
                "reason": "Удаляется только отдельное опорное предложение, включая случай дублирования.",
            }
            variants = [
                ("Deletion", {"changes": [deletion], "comment": deletion["reason"]})
            ]
            for kind, variant in variants:
                changes = copy.deepcopy(variant["changes"])
                rows.append(
                    {
                        **base,
                        "intervention_id": f"{sf['supporting_fact_id']}:{kind}",
                        "intervention_type": kind,
                        "status": variant.get("status", "candidate"),
                        "alternative_answer": variant.get("alternative_answer", ""),
                        "n_changes": len(changes),
                        "n_documents_changed": len({c["doc_id"] for c in changes}),
                        "comment": (
                            variant.get("comment", "") + " " + diagnostic
                        ).strip(),
                        "changes": changes,
                    }
                )
        for scenario_kind, scenario_source in (
            ("Counterfactual", by_scenario),
            ("Nonsensical", by_ns),
        ):
            scenario = scenario_source[ex["question_id"]]
            changes = copy.deepcopy(scenario["changes"])
            flags = by_fact[ex["supporting_facts"][0]["supporting_fact_id"]]
            rows.append(
                {
                    "intervention_id": f"{ex['question_id']}:{scenario_kind}",
                    "question_id": ex["question_id"],
                    "question": ex["question"],
                    "gold_answer": ex["gold_answer"],
                    "supporting_fact_id": "",
                    "anchor_doc_id": "",
                    "anchor_sentence_id": "",
                    "supporting_sentence": "",
                    "intervention_type": scenario_kind,
                    "status": scenario.get("status", "candidate"),
                    "alternative_answer": scenario.get("alternative_answer", ""),
                    "gold_supported": flags.get("gold_supported", "unknown"),
                    "supporting_annotation_complete": flags.get(
                        "supporting_annotation_complete", "unknown"
                    ),
                    "fact_redundant": "",
                    "n_changes": len(changes),
                    "n_documents_changed": len({c["doc_id"] for c in changes}),
                    "approved": "",
                    "comment": scenario.get("comment", ""),
                    "changes": changes,
                }
            )
        control = select_control(ex, by_question[ex["question_id"]], seed=seed)
        doc, sentence = _target(ex, control["doc_id"], control["sentence_id"])
        reason = control["comment"]
        rows.append(
            {
                "intervention_id": f"{ex['question_id']}:Control",
                "question_id": ex["question_id"],
                "question": ex["question"],
                "gold_answer": ex["gold_answer"],
                "supporting_fact_id": "",
                "anchor_doc_id": "",
                "anchor_sentence_id": "",
                "supporting_sentence": "",
                "intervention_type": "Control",
                "status": "candidate",
                "alternative_answer": "",
                "gold_supported": by_fact[
                    ex["supporting_facts"][0]["supporting_fact_id"]
                ].get("gold_supported", "unknown"),
                "supporting_annotation_complete": by_fact[
                    ex["supporting_facts"][0]["supporting_fact_id"]
                ].get("supporting_annotation_complete", "unknown"),
                "fact_redundant": "",
                "n_changes": 1,
                "n_documents_changed": 1,
                "approved": "",
                "comment": f"Одно случайное контрольное удаление на вопрос, seed={seed}. "
                + reason,
                "changes": [
                    {
                        "doc_id": doc["doc_id"],
                        "sentence_id": sentence["sentence_id"],
                        "original_sentence": sentence["text"],
                        "modified_sentence": "",
                        "reason": reason,
                    }
                ],
            }
        )
    errors = validate_interventions(sample, rows)
    if errors:
        raise ValueError("invalid draft: " + "; ".join(errors))
    return rows


def preserve_non_counterfactuals(sample, rows, baseline, question_refinements=()):
    """Keep reviewed Deletion/Control rows, allowing only recorded question fixes."""
    previous = {
        r["intervention_id"]: r
        for r in baseline
        if r["intervention_type"] not in ("Counterfactual", "Nonsensical")
    }
    expected = [
        r
        for r in rows
        if r["intervention_type"] not in ("Counterfactual", "Nonsensical")
    ]
    if len(previous) != len(
        [
            r
            for r in baseline
            if r["intervention_type"] not in ("Counterfactual", "Nonsensical")
        ]
    ) or set(previous) != {r["intervention_id"] for r in expected}:
        raise ValueError("non-counterfactual baseline coverage mismatch")
    refinements = {r["question_id"]: r for r in question_refinements}
    examples = {ex["question_id"]: ex for ex in sample}
    reviewed_flags = {
        r["question_id"]: {
            field: r[field]
            for field in ("gold_supported", "supporting_annotation_complete")
        }
        for r in previous.values()
    }
    merged = []
    for row in rows:
        if row["intervention_type"] in ("Counterfactual", "Nonsensical"):
            merged.append({**copy.deepcopy(row), **reviewed_flags[row["question_id"]]})
            continue
        preserved = copy.deepcopy(previous[row["intervention_id"]])
        ex = examples[preserved["question_id"]]
        if (preserved["question"], preserved["gold_answer"]) != (
            ex["question"],
            ex["gold_answer"],
        ):
            refinement = refinements.get(ex["question_id"])
            if not refinement or (
                preserved["question"],
                preserved["gold_answer"],
                ex["question"],
                ex["gold_answer"],
            ) != (
                refinement["original_question"],
                refinement["original_gold_answer"],
                refinement["question"],
                refinement["gold_answer"],
            ):
                raise ValueError(
                    "baseline question/gold change is not authorized by a recorded refinement"
                )
            preserved.update(question=ex["question"], gold_answer=ex["gold_answer"])
        merged.append(preserved)
    errors = validate_interventions(sample, merged)
    if errors:
        raise ValueError("invalid preserved annotations: " + "; ".join(errors))
    return merged


from modules.interventions import _integer, _target, validate_interventions
