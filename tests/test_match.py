import contextlib
import copy
import json
import sys
import zlib

import pytest
import torch

from ror_set_point.inference import lexical as lexical_mod, match, set_model
from ror_set_point.inference.match import Matcher, chunks, complete_rows, order, read_input, unique
from ror_set_point.inference.retriever import weights_sha256


def h(*parts):
    return zlib.crc32("|".join(parts).encode())


class FakeLexical:
    def __init__(self):
        self.pools, self.used = 0, []

    def pool(self, workers):
        self.pools += 1
        return contextlib.nullcontext(f"pool {self.pools}")

    def top_many(self, texts, k, workers=1, pool=None):
        self.used.append(pool)
        return [[f"r{h('lex', s, str(i)) % 40}" for i in range(k)] for s in texts]

    def submit(self, texts, k, pool):
        return iter(self.top_many(texts, k, pool=pool))


class FakeRetriever:
    def search_ids(self, texts, k):
        return (ids for ids, _, _ in self.search(texts, k))

    def search(self, texts, k):
        for s in texts:
            yield [f"r{h('ret', s, str(i)) % 40}" for i in range(k)], [0.5] * k, None


class FakeSetModel:
    """Each string-candidate pair gets a fixed p; seen keeps the strings of each call."""

    def __init__(self):
        self.seen = []

    @staticmethod
    def p(text, cand):
        return round((h(text, cand) % 1000) / 1000, 4)

    def predict(self, items, batch_size=32, batch_tokens=65536):
        self.seen.append([t for t, _ in items])
        return [[(c, self.p(t, c)) for c in cands if self.p(t, c) >= 0.5] for t, cands in items]


class FakeMatcher(Matcher):
    def __init__(self):
        self.k, self.lexical_k, self.cap, self.seed = 5, 4, 7, 1363
        self.lexical, self.retriever, self.set_model = FakeLexical(), FakeRetriever(), FakeSetModel()
        self.calls = []

    def match(self, texts, *args, **kwargs):
        self.calls.append(list(texts))
        return super().match(texts, *args, **kwargs)


def expected(text, m):
    """The answer of one string, done alone."""
    ids = next(m.retriever.search([text], m.k))[0]
    lex = m.lexical.top_many([text], m.lexical_k)[0]
    cands = order(list(dict.fromkeys(ids + lex))[:m.cap], text, m.seed)
    return [[c, m.set_model.p(text, c)] for c in cands if m.set_model.p(text, c) >= 0.5]


TEXTS = [f"Dept. {i % 11}, University {i % 4}, Country {i % 3}" for i in range(90)]  # 44 distinct


def write_input(tmp_path, kind="jsonl"):
    if kind == "txt":
        path = tmp_path / "in.txt"
        path.write_text("".join(s + "\n" for s in TEXTS), encoding="utf-8")
        return str(path), [str(n) for n in range(len(TEXTS))]
    path = tmp_path / "in.jsonl"
    keys = [n * 3 if n % 2 else f"k{n}" for n in range(len(TEXTS))]
    path.write_text("".join(json.dumps({"id": k, "text": s}) + "\n" for k, s in zip(keys, TEXTS)), encoding="utf-8")
    return str(path), keys


def main(monkeypatch, m, mode, inp, out, *args):
    monkeypatch.setattr(lexical_mod, "LexicalIndex", lambda rows: m.lexical)
    monkeypatch.setattr(match, "Matcher", lambda *a, **kw: m)
    monkeypatch.setattr(set_model.SetMatcher, "from_pretrained", lambda *a, **kw: m.set_model)
    monkeypatch.setattr(match, "read_records", lambda path: [])
    monkeypatch.setattr(sys, "argv", ["match", mode, "--input", inp, "--out", str(out), "--records", "-",
                                      "--retriever", "-", "--set-model", "-", *args])
    match.main()
    return out.read_bytes()


def test_match_uses_overridden_candidates():
    class CustomMatcher(FakeMatcher):
        def candidates(self, texts, workers=1, pool=None):
            assert texts == ["x", "y"] and workers == 4 and pool == "kept"
            return [[], []]

    assert CustomMatcher().match(["x", "y", "x"], workers=4, pool="kept") == [[], [], []]


def test_unique_and_chunks():
    assert unique(["b", "a", "b", "c", "a"]) == (["b", "a", "c"], [0, 1, 0, 2, 1])
    assert list(chunks(range(10), 4)) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert list(chunks(range(5, 10), 4, done=5)) == [[5, 6, 7], [8, 9]]  # cut where a run from row 0 cuts


def test_chunked_output_and_cross_chunk_dedup_cache(tmp_path, monkeypatch):
    inp, keys = write_input(tmp_path)
    one = main(monkeypatch, FakeMatcher(), "run", inp, tmp_path / "one.jsonl", "--chunk-size", "1000")
    m_uncached = FakeMatcher()
    seven_uncached = main(monkeypatch, m_uncached, "run", inp, tmp_path / "seven0.jsonl",
                          "--chunk-size", "7", "--dedup-cache", "0")
    assert one == seven_uncached
    assert [len(c) for c in m_uncached.calls] == [7] * 12 + [6]

    # Default --dedup-cache=200000 computes each distinct string only once across chunks!
    m_cached = FakeMatcher()
    seven_cached = main(monkeypatch, m_cached, "run", inp, tmp_path / "seven_cached.jsonl", "--chunk-size", "7")
    assert one == seven_cached
    assert sum(len(c) for c in m_cached.calls) == len(set(TEXTS))

    rows = [json.loads(x) for x in one.decode().splitlines()]
    assert [r["id"] for r in rows] == keys
    assert any(r["ror_ids"] for r in rows) and not all(r["ror_ids"] for r in rows)


def test_duplicates_are_done_once_and_map_back_to_their_ids(tmp_path, monkeypatch):
    inp, keys = write_input(tmp_path)
    m = FakeMatcher()
    out = main(monkeypatch, m, "run", inp, tmp_path / "out.jsonl", "--chunk-size", "1000")
    assert m.set_model.seen == [list(dict.fromkeys(TEXTS))]
    for k, s, line in zip(keys, TEXTS, out.decode().splitlines()):
        r = json.loads(line)
        assert r["id"] == k
        assert [list(x) for x in zip(r["ror_ids"], r["p"])] == expected(s, FakeMatcher())


def test_candidates_then_answer_is_run(tmp_path, monkeypatch):
    inp, _ = write_input(tmp_path)
    run = main(monkeypatch, FakeMatcher(), "run", inp, tmp_path / "run.jsonl")
    cand = tmp_path / "cand.jsonl"
    main(monkeypatch, FakeMatcher(), "candidates", inp, cand, "--chunk-size", "9")
    m = FakeMatcher()
    assert main(monkeypatch, m, "answer", str(cand), tmp_path / "ans.jsonl",
                "--chunk-size", "10", "--dedup-cache", "0") == run
    assert [len(s) for s in m.set_model.seen] == [len(dict.fromkeys(TEXTS[i:i + 10])) for i in range(0, 90, 10)]
    m_cached = FakeMatcher()
    assert main(monkeypatch, m_cached, "answer", str(cand), tmp_path / "ans_cached.jsonl", "--chunk-size", "10") == run
    assert sum(len(s) for s in m_cached.set_model.seen) == len(set(TEXTS))


def test_lexical_pool_is_made_once_before_matcher_init(tmp_path, monkeypatch):
    inp, _ = write_input(tmp_path)
    events = []
    m = FakeMatcher()
    orig_pool = m.lexical.pool

    def tracked_pool(workers):
        events.append(("pool", workers))
        return orig_pool(workers)

    m.lexical.pool = tracked_pool

    def make_lexical(rows):
        events.append("lexical")
        return m.lexical

    def make_matcher(*a, **kw):
        events.append(("matcher", kw.get("lexical") is m.lexical))
        return m

    monkeypatch.setattr(lexical_mod, "LexicalIndex", make_lexical)
    monkeypatch.setattr(match, "Matcher", make_matcher)
    monkeypatch.setattr(match, "read_records", lambda path: [])
    monkeypatch.setattr(sys, "argv", ["match", "run", "--input", inp, "--out", str(tmp_path / "out.jsonl"),
                                      "--records", "-", "--retriever", "-", "--set-model", "-",
                                      "--chunk-size", "20", "--workers", "4", "--dedup-cache", "0"])
    match.main()
    assert events == ["lexical", ("pool", 4), ("matcher", True)]
    assert m.lexical.pools == 1 and m.lexical.used == ["pool 1"] * 5


def test_retrieval_overlaps_lexical_and_preserves_candidate_order():
    m = FakeMatcher()
    events = []

    def submit(texts, k, pool):
        events.append("submit")

        def results():
            events.append("consume")
            yield from FakeLexical().top_many(texts, k)
        return results()

    def search_ids(texts, k):
        events.append("search")
        yield from FakeRetriever().search_ids(texts, k)

    m.lexical.submit = submit
    m.retriever.search_ids = search_ids
    assert m.candidates(TEXTS, pool=object()) == FakeMatcher().candidates(TEXTS)
    assert events == ["submit", "search", "consume"]
    assert m.match([]) == []


def test_matcher_integer_index_fast_path_matches_string_path():
    ids = [f"r{i}" for i in range(40)]
    rid_to_ix = {x: i for i, x in enumerate(ids)}
    index_calls = []

    class IndexLexical(FakeLexical):
        ror_ids = ids

        def many_indices(self, texts, k, workers=1, pool=None):
            index_calls.append("many_indices")
            return [[rid_to_ix[x] for x in row] for row in self.top_many(texts, k, workers, pool)]

        def submit_indices(self, texts, k, pool):
            index_calls.append("submit_indices")
            return iter([[rid_to_ix[x] for x in row] for row in self.top_many(texts, k, pool=pool)])

    class IndexRetriever(FakeRetriever):
        def __init__(self):
            self.ids = ids

        def search_indices(self, texts, k):
            index_calls.append("search_indices")
            for row in self.search_ids(texts, k):
                yield [rid_to_ix[x] for x in row]

    class IndexSetModel(FakeSetModel):
        def __init__(self):
            super().__init__()
            self.packer = type("P", (), {"ids_list": ids})()

        def predict_indices(self, texts, cand_indices, batch_size=32, batch_tokens=65536, *, pretokenized=None):
            index_calls.append("predict_indices")
            items = [(t, [ids[c] for c in cs]) for t, cs in zip(texts, cand_indices)]
            return self.predict(items, batch_size, batch_tokens)

    fast_m = Matcher.__new__(Matcher)
    fast_m.k, fast_m.lexical_k, fast_m.cap, fast_m.seed = 5, 4, 7, 1363
    fast_m.lexical, fast_m.retriever, fast_m.set_model = IndexLexical(), IndexRetriever(), IndexSetModel()
    ref_m = FakeMatcher()
    assert fast_m.match(TEXTS) == ref_m.match(TEXTS)
    assert index_calls == ["many_indices", "search_indices", "predict_indices"]
    index_calls.clear()
    assert fast_m.match(TEXTS, pool="p") == ref_m.match(TEXTS)
    assert index_calls == ["submit_indices", "search_indices", "predict_indices"]


@pytest.mark.parametrize("kind", ["jsonl", "txt"])
def test_resume_after_a_cut_gives_the_same_file(tmp_path, monkeypatch, kind):
    inp, _ = write_input(tmp_path, kind)
    full = main(monkeypatch, FakeMatcher(), "run", inp, tmp_path / "full.jsonl", "--chunk-size", "7")
    lines = full.splitlines(keepends=True)
    out = tmp_path / "out.jsonl"
    for cut in [0, 5, len(lines[0]), sum(map(len, lines[:30])) + 9, len(full) - 1, len(full)]:
        out.write_bytes(full[:cut])
        with pytest.raises(SystemExit):
            main(monkeypatch, FakeMatcher(), "run", inp, out)
        m = FakeMatcher()
        assert main(monkeypatch, m, "run", inp, out, "--chunk-size", "7", "--resume", "--dedup-cache", "0") == full
        done = full[:cut].count(b"\n")
        assert [len(c) for c in m.calls] == [len(c) for c in chunks(range(done, len(TEXTS)), 7, done)]


def test_resume_early_exit_skips_model_load_and_validation_precedes_truncation(tmp_path, monkeypatch, capsys):
    inp, _ = write_input(tmp_path, "txt")
    out = tmp_path / "out.jsonl"
    # Validation error with --resume must NOT truncate partial --out.
    partial = b'{"id": "0", "ror_ids": [], "p": []}\n{"partial":'
    out.write_bytes(partial)
    monkeypatch.setattr(sys, "argv", ["match", "run", "--input", inp, "--out", str(out),
                                      "--records", "-", "--chunk-size", "0", "--resume"])
    with pytest.raises(SystemExit) as exc:
        match.main()
    assert exc.value.code == 2
    assert out.read_bytes() == partial

    # When --out already has all input rows, --resume exits before loading models or lexical index.
    out.write_text("".join(json.dumps({"id": str(i), "ror_ids": [], "p": []}) + "\n" for i in range(len(TEXTS))))
    called = []
    monkeypatch.setattr(lexical_mod, "LexicalIndex", lambda rows: called.append("lexical"))
    monkeypatch.setattr(match, "Matcher", lambda *a, **kw: called.append("matcher"))
    monkeypatch.setattr(sys, "argv", ["match", "run", "--input", inp, "--out", str(out),
                                      "--records", "-", "--retriever", "-", "--set-model", "-", "--resume"])
    match.main()
    assert called == []
    assert "already complete" in capsys.readouterr().err


def test_read_input_strips_crlf_in_txt(tmp_path):
    p = tmp_path / "crlf.txt"
    p.write_bytes(b"Alpha Univ\r\nBeta Lab\r\nGamma\r")
    assert list(read_input(str(p), "text", "id")) == [("0", "Alpha Univ"), ("1", "Beta Lab"), ("2", "Gamma")]


def test_complete_rows_cuts_a_partial_line(tmp_path):
    p = tmp_path / "out.jsonl"
    assert complete_rows(str(p)) == 0
    p.write_bytes(b'{"a": 1}\n{"a": 2}\n{"a"')
    assert complete_rows(str(p)) == 2 and p.read_bytes() == b'{"a": 1}\n{"a": 2}\n'


def test_weights_sha256_changes_with_the_weights_and_not_with_the_precision():
    torch.manual_seed(0)
    half = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4)).half()
    other = copy.deepcopy(half).float()
    assert weights_sha256(half) == weights_sha256(other)
    with torch.no_grad():
        other[1].bias += 0.5
    assert weights_sha256(half) != weights_sha256(other)
