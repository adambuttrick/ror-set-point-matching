import pytest
import torch
from sentence_transformers import SentenceTransformer, models
from tokenizers import Tokenizer, models as token_models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

from ror_set_point.inference.interaction_encoder import encode_interactions
from ror_set_point.inference.retriever import encode


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("e5")
    vocab = {w: i for i, w in enumerate("<s> <pad> </s> <unk> query : a b c 東京 passage".split())}
    tok = Tokenizer(token_models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>",
                                        model_input_names=["input_ids", "attention_mask"])
    tokenizer.save_pretrained(path)
    config = XLMRobertaConfig(vocab_size=len(vocab), num_hidden_layers=1, hidden_size=16, intermediate_size=32,
                              num_attention_heads=2, max_position_embeddings=32, pad_token_id=1)
    XLMRobertaModel(config).save_pretrained(path)
    return SentenceTransformer(modules=[models.Transformer(str(path), do_lower_case=True),
                                        models.Pooling(16), models.Normalize()], device="cpu",
                               prompts={"query": "query: ", "passage": "passage: "})


@pytest.mark.parametrize("prompt", ["query", "passage"])
def test_interactions(model, prompt):
    texts = ["", "A b c 東京", "a <pad> b", "東京 " * 20, "a"]
    pooled, slots, vectors, ids = encode_interactions(model, texts, prompt, 9, batch_size=2, token_limit=3)
    torch.testing.assert_close(pooled, encode(model, texts, prompt, 9, 2))
    assert ids.dtype == torch.int32
    assert ids.tolist() == [[-1, -1, -1], [6, 7, 8], [6, 7, -1], [9, 9, 9], [6, -1, -1]]
    assert vectors.shape == (5, 3, 128)
    torch.testing.assert_close(vectors.norm(dim=-1), (ids >= 0).float())
    assert slots.shape == (5, 4, 16)
    assert not slots[0].any() and not slots[-1, 1:].any()
    # Each of these four slots is one token, including the token beyond token_limit.
    out = model(model.tokenize([model.prompts[prompt] + texts[1]]))
    torch.testing.assert_close(slots[1], torch.nn.functional.normalize(out["token_embeddings"][0, 3:7], dim=-1))
    assert not any(x.requires_grad for x in (pooled, slots, vectors))
    one = encode_interactions(model, [texts[1]], prompt, 9, token_limit=3)
    torch.testing.assert_close(vectors[1], one[2][0])


def test_empty_interactions(model):
    result = encode_interactions(model, [], "query", 9)
    assert [tuple(x.shape) for x in result] == [(0, 16), (0, 4, 16), (0, 48, 128), (0, 48)]
    assert result[3].dtype == torch.int32


def test_context_tokens_follow_content_after_length_sort(model):
    texts = ["a", "東京 b c", "", "a <pad> b"]
    base = encode_interactions(model, texts, "query", 12, batch_size=2)
    result = encode_interactions(model, texts, "query", 12, batch_size=2, token_layer=1)
    torch.testing.assert_close(result[:4], base)
    ids, hidden = result[-2:]
    assert (hidden[ids < 0] == 0).all()
    out = model(model.tokenize(["query: 東京 b c"]))
    torch.testing.assert_close(hidden[1, :3], out["token_embeddings"][0, 3:6])
    with pytest.raises(ValueError, match="layer"):
        encode_interactions(model, texts, "query", 12, token_layer=8)
