import pytest
import torch

from ror_set_point.common.io import write_jsonl
from ror_set_point.inference.retriever import Retriever


class Encoder(torch.nn.Module):
    def encode(self, texts, prompt_name, **kwargs):
        # The first two records tie, including when the cut falls between them.
        vectors = {"a": [1., 0.], "b": [1., 0.], "c": [0., 1.], "d": [-1., 0.],
                   "x": [1., 0.], "y": [-0.123456, 0.99232]}
        return torch.tensor([vectors[t] for t in texts])


@pytest.fixture
def retriever(tmp_path):
    write_jsonl(str(tmp_path / "records.jsonl"), ({"ror_id": f"id-{t}", "text": t} for t in "abcd"))
    return Retriever(Encoder(), str(tmp_path), device="cpu")


@pytest.mark.parametrize("k", [0, 1, 3, 4])
def test_search_ids_preserves_topk_order_across_chunks(retriever, k):
    texts = ["x", "y", "x", "y", "x"]
    ids = list(retriever.search_ids(texts, k, chunk=2))
    assert ids == [row for row, _, _ in retriever.search(texts, k, chunk=2)]
    assert list(retriever.search_ids([], k)) == []


def test_search_preserves_top_and_positive_scores(retriever):
    texts = ["y", "x", "y"]
    positives = [["id-a", "missing", "id-c"], [], ["id-d", "id-a"]]
    rows = list(retriever.search(texts, 2, positives, chunk=2))
    assert rows[0] == (["id-c", "id-d"], [0.9923, 0.1235], [-0.1235, 0.9923])
    assert rows[1][1:] == ([1., 1.], [])
    assert rows[2][2] == [0.1235, -0.1235]
    assert list(retriever.search(["y"], 2))[0][2] is None
