import torch

from ror_set_point.inference.interaction import _quantize_int8
from ror_set_point.inference.interaction_features import (
    F_DENSE_RANK,
    F_DENSE_RR,
    F_LEX_RANK,
    F_LEX_RR,
    F_POOLED,
    F_REC_EXACT_IDF,
    interaction_features,
)


def test_bidirectional_coverage_and_competing_mentions():
    assert (F_POOLED, F_DENSE_RANK, F_DENSE_RR, F_LEX_RANK, F_LEX_RR, F_REC_EXACT_IDF) == (0, 1, 2, 3, 4, 32)
    # Two organizations share token 1. Each explains a different part of the query.
    qids = torch.tensor([[0, 1, 2, -1]])
    rids = torch.tensor([[1, 2, -1], [0, 1, -1]])
    vectors = torch.eye(3)
    result = interaction_features(
        vectors[qids].half(), qids, vectors[rids].half(), rids, torch.tensor([[1, 0, -1]], dtype=torch.int32),
        torch.tensor([[.75, .5, 1.]], dtype=torch.float16), torch.tensor([[0, 32, -1]]), torch.tensor([[10, 0, -1]]),
        torch.tensor([1., 2., 3.]))
    assert result.shape == (1, 3, 48) and result.dtype == torch.float32
    assert result[0, 2].count_nonzero() == 0
    first = [
        .75, 0, 1, 10, 0, .25, .125, .25, 3, 2, 6, 3,
        2/3, .5, 0, 2/9, 2/3, 2/3, .5, 2/3, .5, 2, 0, .5,
        1, 1, 1, 0, 1, 1, 1, 1, 1, 2, 0, 1,
        1, 1, 1/6, 1/3, 1/6, -1/3, 1/6, 1, 1/3, 0, 0, .5,
    ]
    torch.testing.assert_close(result[0, 0], torch.tensor(first))
    torch.testing.assert_close(result[0, 1, :8], torch.tensor([.5, 32, 0, 0, 1, -.25, -.125, .25]))
    torch.testing.assert_close(result[0, 1, 36:], torch.tensor([1., 1, .5, 1/3, .5, 1/3, .5, 3, 2/3, .5, .5, 1/6]))


def test_padding_cannot_win_against_negative_similarity_and_empty_rows_are_finite():
    qids = torch.tensor([[0, -1], [-1, -1], [0, -1]])
    rids = torch.tensor([[-1, 1]])
    qvec = torch.tensor([[[1.], [torch.nan]]]).expand(3, -1, -1)
    rvec = torch.tensor([[[torch.nan], [-1.]]])
    idx = torch.tensor([[0], [0], [-1]])
    result = interaction_features(qvec, qids, rvec, rids, idx, torch.zeros_like(idx), idx, idx, torch.zeros(2))
    assert result.isfinite().all()
    assert result[1, 0, 12:].count_nonzero() == 0 and result[2].count_nonzero() == 0
    expected = torch.tensor([-1., 0, -1, 0, 0, 0, 0, 0, 0, 0, -1, 0])
    torch.testing.assert_close(result[0, 0, 12:24], expected)
    torch.testing.assert_close(result[0, 0, 24:36], expected)
    assert result[0, 0, 36] == -1 and result[0, 0, 37:].count_nonzero() == 0
    assert result[0, 0, 5:8].count_nonzero() == 0


def test_tied_maxima_and_repeated_tokens_do_not_double_count_matches():
    qids = torch.tensor([[0, 0, 1]])
    rids = torch.tensor([[0, 0, 1], [1, 0, -1]])
    vectors = torch.eye(2)
    idx = torch.tensor([[0, 1]])
    result = interaction_features(vectors[qids], qids, vectors[rids], rids, idx, torch.ones_like(idx),
                                  idx, idx, torch.ones(2))[0]
    assert result[:, 5:8].count_nonzero() == 0
    assert (result[:, [19, 20, 31, 32]] == 1).all()
    torch.testing.assert_close(result[:, [23, 35]], torch.tensor([[1., 1.], [0., 0.]]))
    assert result[:, 37:44].count_nonzero() == 0
    assert (result[:, 44] == .5).all()


def test_pooled_leader_uses_dense_then_lexical_rank_even_when_columns_move():
    qids = torch.tensor([[0, 1]])
    rids = torch.tensor([[0], [1]])
    vectors = torch.eye(2)
    idx = torch.tensor([[1, 0]])
    args = (vectors[qids], qids, vectors[rids], rids)

    def features(index, ranks, lex):
        return interaction_features(*args, index, torch.ones_like(index), ranks, lex, torch.ones(2))

    out = features(idx, idx, idx)
    torch.testing.assert_close(out, features(idx.flip(1), idx.flip(1), idx.flip(1)).flip(1))
    torch.testing.assert_close(out[0, :, 45], torch.tensor([.5, 0.]))
    # Two lexical-only hits tied in pooled score and dense rank=32 break ties by lexical rank.
    ranks = torch.tensor([[32, 32]])
    lex = torch.tensor([[2, 1]])
    lex_tied = features(idx, ranks, lex)
    torch.testing.assert_close(lex_tied, features(idx.flip(1), ranks, lex.flip(1)).flip(1))
    torch.testing.assert_close(lex_tied[0, :, 45], torch.tensor([.5, 0.]))
    assert features(idx[:, :0], idx[:, :0], idx[:, :0]).shape == (1, 0, 48)


def test_asymmetric_token_limits_and_quantized_rvec():
    torch.manual_seed(9)
    qvec = torch.nn.functional.normalize(torch.randn(2, 96, 128), dim=-1)
    rvec = torch.nn.functional.normalize(torch.randn(5, 64, 128), dim=-1)
    qids = torch.randint(0, 20, (2, 96), dtype=torch.int32)
    qids[:, 50:] = -1
    rids = torch.randint(0, 20, (5, 64), dtype=torch.int32)
    rids[:, 40:] = -1
    idx = torch.tensor([[0, 1, 2, -1], [3, 4, 0, 1]])
    scores = torch.tensor([[.8, .6, .4, 0.], [.9, .7, .5, .3]])
    ranks = torch.tensor([[0, 1, 2, 32], [0, 1, 2, 3]])
    lex = torch.tensor([[10, 0, 10, 10], [0, 10, 1, 10]])
    idf = torch.linspace(1., 3., 20)
    exact = interaction_features(qvec, qids, rvec, rids, idx, scores, ranks, lex, idf)
    rvec_q, rvec_scale = _quantize_int8(rvec)
    quant = interaction_features(qvec, qids, rvec_q, rids, idx, scores, ranks, lex, idf, rvec_scale=rvec_scale)
    assert exact.shape == (2, 4, 48) and exact.isfinite().all()
    torch.testing.assert_close(quant, exact, atol=0.03, rtol=0.03)
