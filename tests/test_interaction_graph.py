import math

import pytest
import torch

from ror_set_point.common.io import write_jsonl
from ror_set_point.inference.interaction_graph import RelationIndex


@pytest.fixture
def graph(tmp_path):
    rows = [
        {"ror_id": "lab", "relations": {"parent": [{"id": "univ"}, {"id": "missing"}],
                                       "child": [{"id": "unit"}, {"id": "branch"}]}},
        {"ror_id": "univ", "relations": {"related": [{"id": "peer"}]}},
        {"ror_id": "unit", "relations": {"parent": [{"id": "lab"}]}},
        {"ror_id": "branch"},
        {"ror_id": "peer", "relations": {"parent": [{"id": "peer"}]}},
    ]
    write_jsonl(str(tmp_path / "records.jsonl"), rows)
    return RelationIndex(tmp_path, "cpu")


def test_direct_links_include_reverses_but_not_siblings_or_ancestors(graph):
    index = torch.tensor([[3, 0, -1, 1, 2, 4], [-1] * 6], dtype=torch.int32)
    rel = graph.relation(index)
    expected = torch.zeros((2, 6, 6), dtype=torch.int8)
    expected[0, [0, 1, 4], [1, 3, 1]] = 1
    torch.testing.assert_close(rel, expected - expected.transpose(1, 2))


def test_features_follow_highest_scoring_relative_in_each_direction(graph):
    index = torch.tensor([[0, 2, -1, 1, 3, 4]])
    f = torch.zeros(1, 6, 48)
    f[0, :, 0] = torch.tensor([.25, .5, 1., -.5, .75, .99])
    f[0, :, 2] = torch.tensor([.5, .25, 0., 0., 1., 0.])
    f[0, :, 4] = torch.tensor([.25, 1., 0., .5, 0., 0.])
    f[0, :, 32] = torch.tensor([.2, .6, .9, .3, .45, .8])
    f[0, 2] = torch.nan
    out = graph.features(index, f.half())
    assert out.shape == (1, 6, 12) and out.dtype == torch.float32 and out.isfinite().all()
    expected = [math.log(2), math.log(3), 1, -.5, -.5, .25, .3, 2, .75, .5, -.25, .45]
    torch.testing.assert_close(out[0, 0], torch.tensor(expected), atol=3e-4, rtol=0.)
    assert not out[0, [2, 5]].any()
    assert not out[0, 1, 7:].any()
    assert not out[0, 3, 2:7].any()


def test_ties_use_rank_and_metadata_counts_links_outside_the_candidate_set(graph):
    index = torch.tensor([[0, 2, 3], [0, -1, -1]])
    f = torch.zeros(2, 3, 48)
    f[0, :, 1] = torch.tensor([1, 32, 32])
    f[0, :, 3] = torch.tensor([0, 3, 2])
    f[0, :, 32] = torch.tensor([0., .75, .5])
    out = graph.features(index, f)
    assert out[0, 0, -1] == .5
    torch.testing.assert_close(out, graph.features(index.flip(1), f.flip(1)).flip(1))
    torch.testing.assert_close(out[0, 0, :2], out[1, 0, :2])
    assert not out[1, 0, 2:].any()


def test_no_links_preloaded_rows_and_duplicate_ror_id_guard(tmp_path):
    write_jsonl(str(tmp_path / "records.jsonl"), [{"ror_id": "alone"}])
    graph = RelationIndex(tmp_path, "cpu")
    index = torch.tensor([[0, -1]])
    assert not graph.relation(index).any()
    assert not graph.features(index, torch.ones(1, 2, 48)).any()
    assert graph.features(index[:, :0], torch.ones(1, 0, 48)).shape == (1, 0, 12)
    from_rows = RelationIndex([{"ror_id": "a"}, {"ror_id": "b", "relations": {"parent": [{"id": "a"}]}}], "cpu")
    assert from_rows.relation(torch.tensor([[1, 0]])).tolist() == [[[0, 1], [-1, 0]]]
    with pytest.raises(ValueError, match="duplicate"):
        RelationIndex([{"ror_id": "dup"}, {"ror_id": "dup"}], "cpu")
