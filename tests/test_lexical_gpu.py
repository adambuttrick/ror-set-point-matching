import pickle
import random
from unittest.mock import Mock

import pytest
import torch

from ror_set_point.inference.lexical import LexicalIndex
from ror_set_point.inference.lexical_gpu import SHORT_CAP, GpuLexicalScreener


def _record(i, name, labels=(), aliases=(), acronyms=(), places=()):
    return {
        "ror_id": f"https://ror.org/{i:09d}",
        "status": "active",
        "name": name,
        "acronyms": list(acronyms),
        "labels": [{"v": v, "lang": None} for v in labels],
        "aliases": list(aliases),
        "places": [{"city": c, "region": None, "country": k, "cc": None} for c, k in places],
    }


def _rare_words(rng, n):
    out = []
    seen = set()
    while len(out) < n:
        w = "".join(
            rng.choice("bcdfgklmnprstvz") + rng.choice("aeiou")
            for _ in range(rng.randint(3, 5))
        )
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _build_rich_fixture():
    rng = random.Random(2026)
    generic = [
        "University", "Institute", "Hospital", "National", "Research", "Center",
        "College", "Medical", "Science", "Technology", "School", "Laboratory",
        "Foundation", "Department", "of", "the", "and",
    ]
    rare = _rare_words(rng, 450)
    places = [
        ("Tokyo", "Japan"),
        ("Paris", "France"),
        ("Berlin", "Germany"),
        ("Warsaw", "Poland"),
        ("Istanbul", "Turkey"),
        ("Copenhagen", "Denmark"),
        ("Zagreb", "Croatia"),
        ("Brussels", "Belgium"),
        ("Pisa", "Italy"),
        ("Beijing", "China"),
        ("Seoul", "South Korea"),
        ("Santiago", "Chile"),
    ]

    rows = []
    idx = 0

    def add(name, labels=(), aliases=(), acronyms=(), plc=()):
        nonlocal idx
        rows.append(_record(idx, name, labels=labels, aliases=aliases, acronyms=acronyms, places=plc))
        idx += 1

    # 1. 180 randomized multi-word orgs with labels, aliases, parenthetical names, and places.
    for i in range(180):
        g = rng.sample(generic, rng.randint(0, 4))
        r = rng.sample(rare[:300], rng.randint(1, 3))
        words = g + r
        rng.shuffle(words)
        city, country = places[i % len(places)]
        name = " ".join(w.title() for w in words)
        alias_words = rng.sample(generic, rng.randint(0, 2)) + rng.sample(rare[:300], rng.randint(1, 2))
        alias = " ".join(w.title() for w in alias_words)
        labels = [f"{name} ({city})"] if i % 3 == 0 else []
        aliases = [alias] if i % 2 == 0 else []
        acrs = [f"A{i % 15}X"] if i % 7 == 0 else []
        add(name, labels=labels, aliases=aliases, acronyms=acrs, plc=[(city, country)])

    # 2. Long variant names exceeding SHORT_CAP (16) and exceeding 2 * SHORT_CAP (32).
    long_tokens_22 = rare[300:322]
    long_tokens_38 = rare[322:360]
    long_tokens_17 = rare[360:377]
    add(
        " ".join(w.title() for w in long_tokens_22),
        aliases=[" ".join(w.title() for w in reversed(long_tokens_22))],
        acronyms=["LV22"],
        plc=[("Berlin", "Germany")],
    )
    add(
        " ".join(w.title() for w in long_tokens_38),
        acronyms=["LV38"],
        plc=[("Tokyo", "Japan")],
    )
    add(
        " ".join(w.title() for w in long_tokens_17),
        acronyms=["LV17"],
        plc=[("Paris", "France")],
    )
    # Variant whose ONLY low-df gather token sits past SHORT_CAP (at column 18).
    shared_16 = [f"Commonword{j}" for j in range(16)]
    for k in range(30):
        tail_rare = rare[377 + (k % 5)]
        add(
            " ".join(shared_16 + [f"Extra{k}", f"Tail{k}", tail_rare.title()]),
            plc=[places[k % len(places)]],
        )

    # 3. Diacritics, Turkish/Polish/Danish/Croatian/German folding, ligatures, apostrophes.
    add(
        "İstanbul Üniversitesi Tıp Fakültesi",
        aliases=["Istanbul University Medical School"],
        plc=[("İstanbul", "Turkey")],
    )
    add(
        "Uniwersytet Łódzki",
        aliases=["University of Lodz"],
        plc=[("Łódź", "Poland")],
    )
    add(
        "Københavns Universitet",
        aliases=["University of Copenhagen"],
        plc=[("København", "Denmark")],
    )
    add(
        "Sveučilište Đuro Đaković",
        plc=[("Zagreb", "Croatia")],
    )
    add(
        "Großes Forschungszentrum Straße Cœur d’Orsay",
        aliases=["King's Laboratory for Optics"],
        plc=[("Berlin", "Germany")],
    )

    # 4. CJK bigram records (Chinese, Japanese, Korean).
    add("北京大学", aliases=["Peking University"], acronyms=["PKU"], plc=[("Beijing", "China")])
    add("東京大学", aliases=["University of Tokyo"], acronyms=["UTokyo"], plc=[("Tokyo", "Japan")])
    add("한국과학기술원", aliases=["KAIST"], acronyms=["KAIST"], plc=[("Seoul", "South Korea")])

    # 5. Identical-score ties (25 records sharing the same name and acronym, distinct cities).
    for i in range(25):
        add(
            "Kestrel Meridian Bioengineering Institute",
            acronyms=["KMBI"],
            plc=[(f"Hamlet{i}", "Ruritania")],
        )

    # 6. Permuted-token tie group (same token set in different orders to stress float64 sum parity).
    perm_words = [rare[390 + j].title() for j in range(10)]
    for i in range(12):
        w = perm_words[:]
        rng.shuffle(w)
        add(" ".join(w), plc=[("Paris", "France")])

    # Same for >16 tokens (20 tokens in different orders crossing SHORT_CAP).
    perm_long = [rare[400 + j].title() for j in range(20)]
    for i in range(10):
        w = perm_long[:]
        rng.shuffle(w)
        add(" ".join(w), plc=[("Tokyo", "Japan")])

    # 7. Acronym backfill records (dotted U.L.B., hyphenated IPCF-CNR, >10 sharing same acronym).
    add("Université Libre de Bruxelles", acronyms=["ULB"], plc=[("Brussels", "Belgium")])
    for i in range(14):
        add(f"Vortex Quasar Foundry {i}", acronyms=["IPCF", "CNR", "ULB"], plc=[(f"Port{i}", "Italy")])

    # 8. Pure-generic record to test got < 5.0 rejection.
    add("University of National Research Hospital Center", plc=[("Berlin", "Germany")])

    ix = LexicalIndex(rows)

    # Build 550+ diverse queries covering every branch.
    queries = [
        "",
        "   ",
        ";;; , - |",
        "Completely Unknown Unmatched Organization 99999",
        # Generic-only overlap (got < 5.0)
        "University of National Research Hospital Center",
        "Dept. of Hospital Science, National Center",
        # Partial cov < 0.5 vs >= 0.5
        rare[300].title(),
        " ".join(w.title() for w in long_tokens_22[:5]),
        " ".join(w.title() for w in long_tokens_22[:12]),
        " ".join(w.title() for w in long_tokens_22),
        " ".join(w.title() for w in long_tokens_22[:15] + long_tokens_22[18:]),
        " ".join(w.title() for w in long_tokens_38[:20]),
        " ".join(w.title() for w in long_tokens_38),
        " ".join(w.title() for w in long_tokens_17),
        " ".join(shared_16 + ["Extra3", "Tail3", rare[377 + 3].title()]),
        # Diacritics & folding
        "Istanbul Universitesi Tip Fakultesi, Istanbul",
        "Uniwersytet Lodzki, Lodz, Poland",
        "Kobenhavns Universitet, Denmark",
        "Sveuciliste Duro Dakovic, Zagreb",
        "Grosses Forschungszentrum Strasse Coeur d'Orsay, Berlin",
        "Kings Laboratory for Optics",
        # CJK
        "北京大学物理学院, Beijing",
        "東京大学, Tokyo, Japan",
        "한국과학기술원, Seoul",
        # Ties & place bonuses
        "Kestrel Meridian Bioengineering Institute",
        "Kestrel Meridian Bioengineering Institute, Hamlet7",
        "Kestrel Meridian Bioengineering Institute, Ruritania",
        "Dept. of Robotics, Kestrel Meridian Bioengineering Institute, Hamlet19",
        " ".join(perm_words),
        " ".join(perm_words[:6]),
        " ".join(perm_long),
        " ".join(perm_long[:13]),
        " ".join(perm_long[5:]),
        # Acronyms (dotted, hyphenated, mixed lexical + acronym)
        "U.L.B., Brussels",
        "Department of Chemistry, U.L.B.",
        "IPCF-CNR, Port5, Italy",
        "IPCF-CNR, Pisa",
        "Vortex Quasar Foundry 2, IPCF-CNR, U.L.B.",
        "KMBI, Hamlet11",
        "KMBI, Ruritania",
        "ulb ipcf cnr",  # lowercase should not trigger acronym match
        "LV22, LV38, LV17",
        # >40 segments (exceeding 32-window bitmask path)
        ", ".join([f"Segment{i}" for i in range(42)] + ["Kestrel Meridian Bioengineering Institute", "北京大学"]),
        "; ".join([rows[i]["name"] for i in range(25)] + [f"Noise{i}" for i in range(20)]),
        # >45 tokens in a single window
        " ".join(long_tokens_38 + long_tokens_17),
        " ".join(rare[:50]),
    ]

    # Add 510 randomized realistic affiliation strings.
    seps = [", ", "; ", " - ", " | ", "\n"]
    for i in range(510):
        n_parts = rng.randint(1, 5)
        parts = []
        for _ in range(n_parts):
            r = rng.choice(rows)
            words = r["name"].split()
            if rng.random() < 0.3:
                words = words + [rng.choice(rare + generic)]
            kept = [w for w in words if rng.random() < rng.uniform(0.35, 1.0)]
            if kept:
                parts.append(" ".join(kept))
        if rng.random() < 0.4:
            c, k = rng.choice(places)
            parts.append(c if rng.random() < 0.6 else k)
        if rng.random() < 0.2:
            parts.append(rng.choice(["U.L.B.", "IPCF-CNR", "KMBI", "PKU", "LV22", f"A{i % 15}X"]))
        queries.append(rng.choice(seps).join(parts))

    return ix, queries


@pytest.fixture(scope="module")
def rich_index_and_queries():
    return _build_rich_fixture()


@pytest.mark.parametrize("k", [-5, -1, 0, 1, 5, 10, 25, 100, 150])
def test_gpu_screener_matches_cpu_many_indices_exact(rich_index_and_queries, k):
    ix, queries = rich_index_and_queries
    assert len(ix.ror_ids) >= 250
    assert len(queries) >= 550
    assert int(ix.var_len.max()) > 2 * SHORT_CAP

    screener = GpuLexicalScreener(ix, "cpu")
    assert screener.has_tails is True

    expected = ix.many_indices(queries, k=k)
    got_in_proc = screener.top_many_indices(queries, k=k, pool=None)
    assert got_in_proc == expected


def test_gpu_screener_matches_cpu_with_fork_pool(rich_index_and_queries):
    ix, queries = rich_index_and_queries
    # Cache CPU screener BEFORE opening pool() to verify __getstate__ excludes it cleanly.
    screener = ix.gpu_screener("cpu")
    assert ix.gpu_screener(torch.device("cpu")) is screener

    with ix.pool(2) as pool:
        for k in (-1, 0, 1, 10, 150):
            expected = ix.many_indices(queries, k=k, pool=pool)
            got = screener.top_many_indices(queries, k=k, pool=pool, chunk=64)
            assert got == expected


def test_chunked_pair_budget_and_small_batch_queries_exact(rich_index_and_queries):
    ix, queries = rich_index_and_queries
    subset = queries[:180]
    expected = ix.many_indices(subset, k=15)

    # Force multi-subbatch AND multi-chunk mid-posting-list splitting across both dense lookup and searchsorted fallback.
    screener_dense = GpuLexicalScreener(ix, "cpu", batch_queries=17, pair_budget=37, dense_window_bytes=33_554_432)
    assert screener_dense.top_many_indices(subset, k=15) == expected
    screener_sparse = GpuLexicalScreener(ix, "cpu", batch_queries=17, pair_budget=37, dense_window_bytes=0)
    assert screener_sparse.top_many_indices(subset, k=15) == expected


@pytest.mark.parametrize("gather_df", [40, 5, 1, 0, -1, 10**12])
def test_gather_df_override_and_int32_clamping(rich_index_and_queries, gather_df):
    ix, queries = rich_index_and_queries
    subset = queries[:120]
    screener = GpuLexicalScreener(ix, "cpu")
    tokenized = [ix.tokenize_query(s) for s in subset]
    got = screener.screen_tokenized(tokenized, k=10, gather_df=gather_df)

    expected = []
    for s in subset:
        low = ix.tok.fold(s).lower()
        ids = [n for n, _ in ix.lexical(s, k=10, gather_df=gather_df, low=low)]
        if len(ids) < 10:
            ids = list(dict.fromkeys(ids + ix.acronyms(s, per=10, low=low)))[:10]
        expected.append(ids)
    assert got == expected


def test_can_use_gpu_and_device_checks(rich_index_and_queries):
    ix, _ = rich_index_and_queries
    assert ix.can_use_gpu() is True
    assert ix.can_use_gpu(None) is True
    assert ix.can_use_gpu("cuda") is True
    assert ix.can_use_gpu(torch.device("cuda:0")) is True
    assert ix.can_use_gpu("cpu") is False
    assert ix.can_use_gpu(torch.device("cpu")) is False
    assert ix.can_use_gpu("mps") is False
    assert ix.can_use_gpu(torch.device("mps")) is False

    with pytest.raises(ValueError, match="float64"):
        GpuLexicalScreener(ix, "mps")


def test_custom_ranked_subclass_and_stub_fallback(rich_index_and_queries):
    ix, queries = rich_index_and_queries
    subset = queries[:30]

    class ReverseRanked(LexicalIndex):
        def ranked(self, s):
            return list(reversed(super().ranked(s)))

    rows = [
        _record(i, f"Custom Org {i}", acronyms=[f"C{i}"], places=[(f"City{i}", "France")])
        for i in range(40)
    ]
    sub = ReverseRanked(rows)
    assert sub.can_use_gpu() is False
    assert sub.can_use_gpu("cuda") is False

    screener = GpuLexicalScreener(sub, "cpu")
    sub_queries = ["Custom Org 3", "Custom Org 12, City12", "Unknown", ""]
    for k in (-1, 0, 1, 5):
        expected = sub.many_indices(sub_queries, k=k)
        assert screener.top_many_indices(sub_queries, k=k) == expected
        tokenized = [sub.tokenize_query(s) for s in sub_queries]
        assert screener.screen_tokenized(tokenized, k=k) == expected

    # Bare stub without vocab (like test_lexical_indices.py).
    stub = LexicalIndex.__new__(LexicalIndex)
    stub.ror_ids = ["r0", "r1", "r2"]
    stub.ranked = lambda s: [2, 0] if s else []
    assert stub.can_use_gpu() is False
    stub_screener = GpuLexicalScreener(stub, "cpu")
    assert stub_screener.top_many_indices(["a", ""], k=2) == [[2, 0], []]
    assert stub_screener.screen_tokenized([("a", "a", []), ("", "", [])], k=1) == [[2], []]

    # Dynamic override after constructing screener.
    patched_screener = GpuLexicalScreener(ix, "cpu")
    assert len(patched_screener.top_many_indices(subset[:3], k=5)) == 3


def test_empty_index_acronym_only_and_zero_idf_edge_cases():
    # Completely empty index.
    empty_ix = LexicalIndex([])
    empty_sc = GpuLexicalScreener(empty_ix, "cpu")
    assert empty_sc.top_many_indices([], k=10) == []
    assert empty_sc.top_many_indices(["Anything", ""], k=10) == [[], []]
    assert empty_sc.screen_tokenized([], k=10) == []

    # Acronym-only records (N_var == 0, V_vocab == 0, non-empty acr).
    acr_ix = LexicalIndex([
        _record(0, "", acronyms=["SOLO"], places=[("Oslo", "Norway")]),
        _record(1, "   ", acronyms=["SOLO"], places=[("Rome", "Italy")]),
    ])
    assert len(acr_ix.variants) == 0 and len(acr_ix.vocab) == 0
    acr_sc = GpuLexicalScreener(acr_ix, "cpu")
    acr_queries = ["SOLO, Rome", "SOLO, Oslo", "S.O.L.O.", "Nothing"]
    for k in (0, 1, 10):
        assert acr_sc.top_many_indices(acr_queries, k=k) == acr_ix.many_indices(acr_queries, k=k)

    # Single-record index where all token IDFs are 0.0 (pre_var is empty).
    single_ix = LexicalIndex([
        _record(0, "Only Institute", acronyms=["OI"], places=[("Lima", "Peru")]),
    ])
    assert len(single_ix.pre_var) == 0
    single_sc = GpuLexicalScreener(single_ix, "cpu")
    for k in (0, 1, 5):
        qs = ["Only Institute", "OI", "Other"]
        assert single_sc.top_many_indices(qs, k=k) == single_ix.many_indices(qs, k=k)


def test_manual_tokenized_empty_windows_and_duplicate_tokens(rich_index_and_queries):
    ix, queries = rich_index_and_queries
    screener = GpuLexicalScreener(ix, "cpu")
    sample = queries[20:45]
    # Inject empty windows and duplicated token IDs inside windows.
    noisy = []
    for s in sample:
        s0, low, win_ids = ix.tokenize_query(s)
        noisy_wins = [[]] + [w + w for w in win_ids] + [[]]
        noisy.append((s0, low, noisy_wins))
    assert screener.screen_tokenized(noisy, k=10) == ix.many_indices(sample, k=10)
    # Also accept generator input to screen_tokenized and top_many_indices.
    assert screener.screen_tokenized(iter(noisy), k=10) == ix.many_indices(sample, k=10)
    assert screener.top_many_indices(iter(sample), k=10) == ix.many_indices(sample, k=10)


def test_skips_acronyms_when_lexical_fills_k_and_pickle_excludes_screeners(rich_index_and_queries, monkeypatch):
    ix, _ = rich_index_and_queries
    screener = ix.gpu_screener("cpu")
    assert len(ix._gpu_screeners) >= 1

    # Pickling excludes cached screeners so fork pools never serialize tensors.
    restored = pickle.loads(pickle.dumps(ix))
    assert restored._gpu_screeners == {}

    # When lexical results already fill k, acronyms() is not invoked.
    acronyms_mock = Mock(wraps=ix.acronyms)
    monkeypatch.setattr(ix, "acronyms", acronyms_mock)
    res = screener.top_many_indices(["Kestrel Meridian Bioengineering Institute, KMBI"], k=10)
    assert len(res[0]) == 10
    acronyms_mock.assert_not_called()


def test_deterministic_algorithms_mode_compatible(rich_index_and_queries):
    ix, queries = rich_index_and_queries
    subset = queries[:60]
    screener = GpuLexicalScreener(ix, "cpu")
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert screener.top_many_indices(subset, k=10) == ix.many_indices(subset, k=10)
    finally:
        torch.use_deterministic_algorithms(prev)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_screener_matches_cpu_exact(rich_index_and_queries):
    ix, queries = rich_index_and_queries
    screener = ix.gpu_screener("cuda")
    assert screener.device.type == "cuda"
    for k in (-1, 0, 1, 10, 150):
        assert screener.top_many_indices(queries, k=k) == ix.many_indices(queries, k=k)


def test_neumaier_float64_sum_matches_python_sum_across_short_cap_boundary():
    """Verify 1-ULP Neumaier parity on full-match ties across >16 tokens (where naive += would flip)."""
    rng = random.Random(77)
    vocab_words = _rare_words(rng, 40)
    # Create distinct background frequencies so each word has a distinct irrational log(N/df) IDF.
    rows = []
    idx = 0
    for i, w in enumerate(vocab_words):
        for j in range(1 + (i % 7)):
            rows.append(_record(idx, f"{w.title()} Filler{idx}", places=[("CityA", "CountryA")]))
            idx += 1

    # Add 24 tied records with the exact same 20 tokens in different permutations (crossing SHORT_CAP=16).
    base_20 = vocab_words[:20]
    tied_start = idx
    for i in range(24):
        perm = base_20[:]
        rng.shuffle(perm)
        rows.append(_record(idx, " ".join(w.title() for w in perm), places=[("CityB", "CountryB")]))
        idx += 1

    ix = LexicalIndex(rows)
    screener = GpuLexicalScreener(ix, "cpu")
    assert screener.has_tails is True

    # Confirm naive left-to-right float64 addition actually differs from Python sum() on some of these variants!
    naive_diffs = 0
    for vi in range(len(ix.variants)):
        n, t = ix.variants[vi]
        if n >= tied_start:
            lr = 0.0
            for w in t:
                lr += ix.idf[w]
            if lr != ix.var_tot[vi]:
                naive_diffs += 1
    assert naive_diffs > 0

    queries = [
        " ".join(w.title() for w in base_20),
        " ".join(w.title() for w in reversed(base_20)),
        " ".join(w.title() for w in base_20[:18]),
        " ".join(w.title() for w in base_20[2:]),
    ]
    for k in (1, 5, 10, 24, 30):
        assert screener.top_many_indices(queries, k=k) == ix.many_indices(queries, k=k)


def test_tokenize_query_and_can_use_gpu_none_do_not_import_torch(monkeypatch):
    import sys

    ix = LexicalIndex([_record(0, "Alpha Beta Institute", acronyms=["ABI"], places=[("Oslo", "Norway")])])
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    s, low, win_ids = ix.tokenize_query("Alpha Beta Institute, Oslo")
    assert s == "Alpha Beta Institute, Oslo"
    assert low == "alpha beta institute, oslo"
    assert len(win_ids) >= 1
    assert ix.can_use_gpu() is True
    assert "torch" not in sys.modules


@pytest.mark.parametrize("max_tokens", [1, SHORT_CAP, SHORT_CAP + 1])
def test_exact_short_cap_boundary_lengths(max_tokens):
    """Test indexes whose maximum variant length is 1, exactly SHORT_CAP (16), and SHORT_CAP + 1 (17)."""
    rng = random.Random(100 + max_tokens)
    words = _rare_words(rng, 250)
    rows = []
    for i in range(60):
        length = max_tokens if i < 10 else rng.randint(1, max_tokens)
        toks = rng.sample(words, length)
        rows.append(_record(i, " ".join(w.title() for w in toks), acronyms=[f"B{i % 5}"], places=[(f"City{i}", "Japan")]))

    ix = LexicalIndex(rows)
    assert int(ix.var_len.max()) == max_tokens
    screener = GpuLexicalScreener(ix, "cpu")
    assert screener.head_cap == min(SHORT_CAP, max_tokens)
    assert screener.has_tails is (max_tokens > SHORT_CAP)

    queries = [rows[i]["name"] for i in range(25)]
    queries += [" ".join(rows[i]["name"].split()[: max(1, max_tokens // 2 + 1)]) for i in range(10)]
    queries += ["B0, City0", "B3, Japan", "Unknown", ""]
    for k in (0, 1, 5, 10, 50):
        assert screener.top_many_indices(queries, k=k) == ix.many_indices(queries, k=k)


def test_mps_auto_activation_disabled_when_available(rich_index_and_queries):
    ix, _ = rich_index_and_queries
    if torch.backends.mps.is_available():
        assert ix.can_use_gpu(torch.device("mps")) is False
        with pytest.raises(ValueError, match="float64"):
            ix.gpu_screener("mps")
