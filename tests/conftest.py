"""Shared test samples.

Same format as the real ADE-Corpus-V2, but every line is deliberately designed.
"""

from pathlib import Path

import pytest

N_PMIDS = 30
# 120 * 0.8 = 96, make sure one positive sentence exist in the 10 fold of the rest data,
# or the stratifiedkfold will occur an error.


def write_fake_corpus(raw_dir: Path, n_pmids: int = N_PMIDS) -> dict:
    """Write sample raw files and return the known correct answers."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    rel, neg = [], []

    # Ordinary papers: 1 positive and 3 negative sentences each
    for i in range(n_pmids):
        pmid = str(1000 + i)
        rel.append(f"{pmid}|Drug{i} caused rash in patient {i}.|rash|0|1|drug{i}|0|1")
        for j in range(3):
            neg.append(f"{pmid} NEG Patient {i} received drug{i} for routine care {j}.")

    # Edge case 1: one sentence with two relations -> two raw lines, one sentence after deduplicate
    s = "Aspirin caused rash and fever."
    rel.append(f"2000|{s}|rash|0|1|aspirin|0|1")
    rel.append(f"2000|{s}|fever|0|1|aspirin|0|1")

    # Edge case 2: a "|" inside the sentence
    rel.append("2001|Value a|b rose after lithium.|toxicity|0|1|lithium|0|1")

    # Edge case 3: a duplicated negative sentence
    neg.append("2002 NEG Duplicated negative sentence.")
    neg.append("2002 NEG Duplicated negative sentence.")

    (raw_dir / "DRUG-AE.rel").write_text("\n".join(rel) + "\n", encoding="utf-8")
    (raw_dir / "ADE-NEG.txt").write_text("\n".join(neg) + "\n", encoding="utf-8")

    return {
        "pos_lines": n_pmids + 3,
        "pos_sentences": n_pmids + 2,
        "neg_lines": 3 * n_pmids + 2,
        "neg_sentences": 3 * n_pmids + 1,
        "pmids": n_pmids + 3,
    }


@pytest.fixture
def fake_raw(tmp_path: Path) -> tuple[Path, dict]:
    """Every test gets a fresh copy of the samples in its own temporary folder."""
    raw_dir = tmp_path / "raw"
    expected = write_fake_corpus(raw_dir)
    return raw_dir, expected
