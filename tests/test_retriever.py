import pytest
import torch

from ror_set_point.common.io import content_sha256, sha256, write_jsonl
from ror_set_point.inference.retriever import Retriever


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def encode(self, texts, prompt_name, **kwargs):
        self.calls += 1
        # The first two records tie, including when the cut falls between them.
        vectors = {"a": [1., 0.], "b": [1., 0.], "c": [0., 1.], "d": [-1., 0.],
                   "x": [1., 0.], "y": [-0.123456, 0.99232]}
        return torch.tensor([vectors[t] for t in texts])


@pytest.fixture
def retriever(tmp_path):
    write_jsonl(str(tmp_path / "records.jsonl"), ({"ror_id": f"id-{t}", "text": t} for t in "abcd"))
    return Retriever(Encoder(), str(tmp_path), device="cpu")


@pytest.mark.parametrize("k", [0, 1, 3, 4, 32])
def test_search_ids_and_indices_preserve_topk_order_across_chunks(retriever, k):
    texts = ["x", "y", "x", "y", "x"]
    ids = list(retriever.search_ids(texts, k, chunk=2))
    indices = list(retriever.search_indices(texts, k, chunk=2))
    assert ids == [row for row, _, _ in retriever.search(texts, k, chunk=2)]
    assert [[retriever.ids[i] for i in row] for row in indices] == ids
    assert list(retriever.search_ids([], k)) == []
    assert list(retriever.search_indices([], k)) == []


def test_search_preserves_top_and_positive_scores(retriever):
    texts = ["y", "x", "y"]
    positives = [["id-a", "missing", "id-c"], [], ["id-d", "id-a"]]
    rows = list(retriever.search(texts, 2, positives, chunk=2))
    assert rows[0] == (["id-c", "id-d"], [0.9923, 0.1235], [-0.1235, 0.9923])
    assert rows[1][1:] == ([1., 1.], [])
    assert rows[2][2] == [0.1235, -0.1235]
    assert list(retriever.search(["y"], 2))[0][2] is None


def test_skip_encode_and_content_sha256_gzip_equivalence(tmp_path):
    rows = [{"ror_id": f"id-{t}", "text": t} for t in "abcd"]
    plain_dir = tmp_path / "plain"
    gz_dir = tmp_path / "gz"
    plain_dir.mkdir()
    gz_dir.mkdir()
    write_jsonl(str(plain_dir / "train.jsonl"), rows)
    write_jsonl(str(gz_dir / "records.jsonl.gz"), rows)
    assert content_sha256(plain_dir / "train.jsonl") == sha256(plain_dir / "train.jsonl")
    assert content_sha256(gz_dir / "records.jsonl.gz") == content_sha256(plain_dir / "train.jsonl")

    enc = Encoder()
    r = Retriever(enc, str(gz_dir), device="cpu", rows=rows, skip_encode=True)
    assert enc.calls == 0 and r.vectors is None
    assert r.records_sha == content_sha256(plain_dir / "train.jsonl")
