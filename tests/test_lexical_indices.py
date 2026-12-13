from unittest.mock import Mock

import numpy as np
import pytest

from ror_set_point.common.io import write_jsonl
from ror_set_point.inference import lexical


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    path = tmp_path_factory.mktemp("index")
    rows = []
    for i in range(1200):
        name = "North Valley Research Laboratory" if i < 120 else f"Clinic{i}"
        rows.append(dict(ror_id=str(i), name=name, aliases=[], labels=[],
                         places=[dict(city=f"Town{i}", country="Spain")],
                         acronyms=["NVRL"] if i < 120 else ["CP"] if i < 140 else []))
    write_jsonl(str(path / "records.jsonl"), rows)
    return lexical.LexicalIndex(path)


TEXTS = ["North Valley Research Laboratory", "North Valley Research Laboratory, NVRL, Town37",
         "N.V.R.L.", "Clinic120, CP, Town120", "CP-NVRL", "Unknown", "Clinic150",
         "North Valley, Research Laboratory; North Valley", "Clinic150, Clinic151, Clinic150",
         ";".join(f"Clinic{i}" for i in range(200, 220)), ""]


@pytest.mark.parametrize("k", [-1, 0, 1, 5, 10, 20, 100, 130])
def test_index_worker_matches_original_rank_order(index, monkeypatch, k):
    monkeypatch.setattr(lexical, "_index", index)
    assert lexical._index_part((TEXTS, k)) == [index.ranked(s)[:k] for s in TEXTS]


def test_worker_skips_acronyms_on_full_name_cut_and_preserves_per_acronym_limit(index, monkeypatch):
    monkeypatch.setattr(lexical, "_index", index)
    acronyms = Mock(wraps=index.acronyms)
    monkeypatch.setattr(index, "acronyms", acronyms)
    full, partial = lexical._index_part(([TEXTS[1], TEXTS[3]], 20))
    assert len(full) == 20 and full[0] == 37
    assert partial[0] == 120 and len(set(partial)) == len(partial) == 10
    acronyms.assert_called_once_with(TEXTS[3], per=10)


def test_worker_window_mask_matches_search_and_resets_even_for_repeated_tokens(index):
    bits = np.zeros(len(index.vocab), dtype=np.uint32)
    for n in (32, 1, 33, 5):
        wins = [set(index.tok.tokens(f"Clinic{150 + i % 4} North Valley")) for i in range(n)]
        wins[-1].add("clinic299")
        expected = list(index.screen(wins))
        assert any(j == n - 1 for j, _ in expected)
        assert list(index.screen(wins, window_bits=bits)) == expected
        assert not bits.any()
