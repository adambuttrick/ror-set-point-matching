import os
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from ror_set_point.common.io import write_jsonl
from ror_set_point.inference import lexical


def _sample_rows():
    rows = []
    for i in range(1200):
        name = "North Valley Research Laboratory" if i < 120 else f"Clinic{i}"
        rows.append(dict(ror_id=str(i), name=name, aliases=[], labels=[],
                         places=[dict(city=f"Town{i}", country="Spain")],
                         acronyms=["NVRL"] if i < 120 else ["CP"] if i < 140 else []))
    return rows


@pytest.fixture(scope="module")
def sample_rows():
    return _sample_rows()


@pytest.fixture(scope="module")
def index(tmp_path_factory, sample_rows):
    path = tmp_path_factory.mktemp("index")
    write_jsonl(str(path / "records.jsonl"), sample_rows)
    return lexical.LexicalIndex(path)


TEXTS = ["North Valley Research Laboratory", "North Valley Research Laboratory, NVRL, Town37",
         "N.V.R.L.", "Clinic120, CP, Town120", "CP-NVRL", "Unknown", "Clinic150",
         "North Valley, Research Laboratory; North Valley", "Clinic150, Clinic151, Clinic150",
         ";".join(f"Clinic{i}" for i in range(200, 220)), ""]

K_VALUES = [-1, 0, 1, 5, 10, 20, 100, 130]


def test_init_from_preloaded_records_matches_directory(index, sample_rows):
    from_list = lexical.LexicalIndex(sample_rows)
    from_iter = lexical.LexicalIndex(iter(sample_rows))
    for alt in (from_list, from_iter):
        assert alt.ror_ids == index.ror_ids
        assert alt.places == index.places
        assert alt.variants == index.variants
        assert alt.acr == index.acr
        assert alt.vocab == index.vocab
        assert np.array_equal(alt.var_tot, index.var_tot)
        assert alt.many_indices(TEXTS, 10) == index.many_indices(TEXTS, 10)
        assert alt.top_many(TEXTS, 10) == index.top_many(TEXTS, 10)
    assert index.var_tot.dtype == np.float64
    assert index.var_tot.tolist() == [sum(index.idf.get(w, 0.0) for w in t) for _, t in index.variants]


@pytest.mark.parametrize("k", K_VALUES)
def test_index_worker_matches_original_rank_order(index, monkeypatch, k):
    monkeypatch.setattr(lexical, "_index", index)
    assert lexical._index_part((TEXTS, k)) == [index.ranked(s)[:k] for s in TEXTS]


@pytest.mark.parametrize("k", K_VALUES)
def test_top_and_indices_match_ranked_in_process_and_workers(index, k):
    expected = [index.ranked(s)[:k] for s in TEXTS]
    expected_ids = [[index.ror_ids[n] for n in ids] for ids in expected]
    assert [index.top_indices(s, k) for s in TEXTS] == expected
    assert index.many_indices(TEXTS, k, workers=1) == expected
    assert index.many_indices(TEXTS, k, workers=2, chunk=4) == expected
    assert [index.top(s, k) for s in TEXTS] == expected_ids
    assert index.top_many(TEXTS, k, workers=1) == expected_ids
    assert index.top_many(TEXTS, k, workers=2, chunk=4) == expected_ids


def test_persistent_pool_and_empty_inputs_match_ranked(index):
    with index.pool(2) as pool:
        for k in K_VALUES:
            expected = [index.ranked(s)[:k] for s in TEXTS]
            expected_ids = [[index.ror_ids[n] for n in ids] for ids in expected]
            assert index.many_indices(TEXTS, k, chunk=4, pool=pool) == expected
            assert index.top_many(TEXTS, k, chunk=4, pool=pool) == expected_ids
            assert index.many_indices([], k, workers=1) == []
            assert index.many_indices([], k, workers=2, chunk=4) == []
            assert index.many_indices([], k, chunk=4, pool=pool) == []
            assert index.top_many([], k, workers=1) == []
            assert index.top_many([], k, workers=2, chunk=4) == []
            assert index.top_many([], k, chunk=4, pool=pool) == []


def test_custom_ranked_override_works_without_vocab():
    stub = lexical.LexicalIndex.__new__(lexical.LexicalIndex)
    stub.ror_ids = ["r0", "r1", "r2"]
    stub.ranked = lambda s: [2, 0] if s else []
    assert stub.top_indices("a", 1) == [2]
    assert stub.many_indices(["a", ""], 2) == [[2, 0], []]
    assert stub.top("a", 2) == ["r2", "r0"]
    assert stub.top_many(["a", ""], 1) == [["r2"], []]


def test_worker_skips_acronyms_on_full_name_cut_and_preserves_per_acronym_limit(index, monkeypatch):
    monkeypatch.setattr(lexical, "_index", index)
    acronyms = Mock(wraps=index.acronyms)
    monkeypatch.setattr(index, "acronyms", acronyms)
    full, partial = lexical._index_part(([TEXTS[1], TEXTS[3]], 20))
    assert len(full) == 20 and full[0] == 37
    assert partial[0] == 120 and len(set(partial)) == len(partial) == 10
    acronyms.assert_called_once_with(TEXTS[3], per=10, low=index.tok.fold(TEXTS[3]).lower())


def test_worker_window_mask_matches_search_and_resets_even_for_repeated_tokens(index):
    bits = np.zeros(len(index.vocab), dtype=np.uint32)
    for n in (32, 1, 33, 5):
        wins = [set(index.tok.tokens(f"Clinic{150 + i % 4} North Valley")) for i in range(n)]
        wins[-1].add("clinic299")
        expected = list(index.screen(wins))
        assert any(j == n - 1 for j, _ in expected)
        assert list(index.screen(wins, window_bits=bits)) == expected
        assert not bits.any()


def test_screen_zeroes_window_bits_after_mid_screen_error(index):
    class DirtyCheckBits(np.ndarray):
        saw_dirty = False

        def __getitem__(self, key):
            if np.asarray(self).any():
                self.saw_dirty = True
            raise RuntimeError("mid-screen failure")

    bits = np.zeros(len(index.vocab), dtype=np.uint32).view(DirtyCheckBits)
    wins = [set(index.tok.tokens("North Valley Research Laboratory")), set(index.tok.tokens("Clinic150"))]
    with pytest.raises(RuntimeError, match="mid-screen failure"):
        index.screen(wins, window_bits=bits)
    assert bits.saw_dirty
    assert not np.asarray(bits).any()


def test_init_worker_sets_omp_and_optional_torch_threads(index, monkeypatch):
    monkeypatch.setattr(lexical, "_index", None)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    lexical._init_worker(index)
    assert lexical._index is index
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert "torch" not in sys.modules

    fake_torch = Mock()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    lexical._init_worker(index)
    fake_torch.set_num_threads.assert_called_once_with(1)


def test_pool_freezes_and_unfreezes_gc(index, monkeypatch):
    import gc
    events = []
    monkeypatch.setattr(gc, "freeze", lambda: events.append("freeze"))
    monkeypatch.setattr(gc, "unfreeze", lambda: events.append("unfreeze"))
    with index.pool(1) as p:
        assert events == ["freeze"]
        assert list(index.submit(["Clinic150"], 3, p)) == [index.top("Clinic150", 3)]
    assert events == ["freeze", "unfreeze"]
