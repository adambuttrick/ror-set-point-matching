from types import SimpleNamespace

import torch

from ror_set_point.common.io import write_jsonl
from ror_set_point.inference import interaction, lexical


def test_lexical_indices_are_consumed_one_feature_batch_at_a_time(tmp_path, monkeypatch):
    names = [f"r{i}" for i in range(35)]
    write_jsonl(str(tmp_path / "records.jsonl"), [{"ror_id": x, "text": x} for x in names])
    model = torch.nn.Linear(1, 1)
    model.tokenizer = ["a"]
    r = SimpleNamespace(model=model, vectors=torch.arange(35, 0, -1.).view(-1, 1), ids=names,
                        index={x: i for i, x in enumerate(names)}, device=torch.device("cpu"), query_length=512)
    lx = lexical.LexicalIndex.__new__(lexical.LexicalIndex)
    lx.ror_ids = names
    lx.ranked = lambda s: [0, 32 + int(s) % 3] if int(s) % 2 == 0 else []
    monkeypatch.setattr(lexical, "_index", lx)
    m = SimpleNamespace(k=32, cap=42, lexical_k=10, retriever=r, lexical=lx)
    events = []

    def imap(fn, tasks):
        events.append("submit")
        return (fn(task) for task in tasks)

    def encode(model, texts, prompt, limit):
        events.append(prompt)
        n = len(texts)
        return torch.ones(n, 1), torch.ones(n, 4, 1), torch.ones(n, 1, 1), torch.zeros(n, 1, dtype=torch.long)

    def features(qvec, qids, rvec, rids, ix, scores, ranks, lex, idf):
        events.append(("features", len(ix)))
        return torch.stack((scores, ranks, lex), -1)

    monkeypatch.setattr(interaction, "encode_interactions", encode)
    monkeypatch.setattr(interaction, "interaction_features", features)
    table = interaction.InteractionIndex(m, tmp_path)
    texts = list(map(str, range(1025)))
    original = lx.ranked

    def ranked(s):
        if int(s) % 512 == 0:
            events.append(("lexical", int(s)))
        return original(s)

    lx.ranked = ranked
    piped = table.prepare(texts, SimpleNamespace(imap=imap))
    assert events == ["passage", "submit", "query", ("lexical", 0), ("features", 512),
                      ("lexical", 512), ("features", 512), ("lexical", 1024), ("features", 1)]
    torch.testing.assert_close(piped, table.prepare(texts))
    assert piped.index[-1, 32:].tolist() == [-1, 33] + [-1] * 8
    assert piped.features[-1, [0, 33], 2].tolist() == [0, 1]


def test_aligned_pipeline_scores_before_next_lexical_batch_and_gates_once(tmp_path, monkeypatch):
    torch.manual_seed(4)
    names = [f"r{i}" for i in range(33)]
    write_jsonl(str(tmp_path / "records.jsonl"), [{"ror_id": x, "text": x} for x in names])
    model = torch.nn.Linear(1, 1)
    model.tokenizer = ["a", "b"]
    r = SimpleNamespace(model=model, vectors=torch.linspace(1, 0, 33)[:, None], ids=names,
                        index={x: i for i, x in enumerate(names)}, device=torch.device("cpu"), query_length=512)
    events = []

    def submit(texts, k, pool):
        for i in range(len(texts)):
            if i % 512 == 0:
                events.append(("lexical", i))
            yield [] if i % 2 else ["r32"]

    def encode(model, texts, prompt, limit, token_layer):
        n = len(texts)
        events.append((prompt, n))
        gen = torch.Generator().manual_seed(n)
        return (torch.ones(n, 1), torch.randn(n, 4, 768, generator=gen), torch.ones(n, 1, 1),
                torch.arange(n)[:, None] % 2, torch.randn(n, 1, 768, generator=gen))

    monkeypatch.setattr(interaction, "encode_interactions", encode)
    m = SimpleNamespace(k=32, cap=42, lexical_k=10, retriever=r, lexical=SimpleNamespace(submit=submit))
    table = interaction.InteractionIndex(m, tmp_path, aligned=True)
    scorer = interaction.InteractionScorer(table)
    scorer.project_records()
    scorer.register_forward_pre_hook(lambda _, args: events.append(("forward", len(args[1].index))))
    scorer.gate.register_forward_pre_hook(lambda _, args: events.append(("gate", len(args[0]))))
    texts, pool = list(map(str, range(513))), object()
    batch, p, risk = table.prepare_scored(texts, pool, scorer)
    assert events == [("passage", 33), ("query", 513), ("lexical", 0), ("forward", 512),
                      ("lexical", 512), ("forward", 1), ("gate", 513)]
    assert not scorer.training and not p.requires_grad and not risk.requires_grad
    expected = table.prepare(texts, pool)
    torch.testing.assert_close(batch, expected)
    torch.testing.assert_close((p, risk), scorer.score(table.slots, expected), rtol=0, atol=0)
