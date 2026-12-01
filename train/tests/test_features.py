"""8-bit vectors, pooling, and an item's feature vector. Every test uses the toy base (helpers.py);
none downloads."""

import math

import numpy as np
import pytest

from chatcls import features
from chatcls.items import Item, Turn
from helpers import VECTORS, toy_tokenizer

TOKENIZER_JSON = toy_tokenizer().to_str()
D = VECTORS.shape[1]


def toy_embedder() -> features.Embedder:
    return features.Embedder(TOKENIZER_JSON, *features.quantize(VECTORS))


def _item(turns) -> Item:
    return Item("x", "wildchat", "chatgpt", tuple(Turn(role, text) for role, text in turns))


def test_quantization_is_per_row_and_round_trips_within_half_a_step():
    # Rows on very different scales, as in the potion bases (a row's largest |value| runs from 0.08
    # to 52), and an all-zero row.
    sizes = np.array([[0.01], [0.3], [1.0], [8.0], [52.0], [0.0]])
    v = (np.random.default_rng(20261201).standard_normal((6, 64)) * sizes).astype(np.float32)
    q, scale = features.quantize(v)
    assert (q.dtype, q.shape, scale.dtype, scale.shape) == (np.int8, (6, 64), np.float32, (6,))
    peak = np.abs(v).max(axis=1)
    np.testing.assert_allclose(scale[:5], peak[:5] / 127, rtol=1e-7)
    assert (np.abs(q[:5]).max(axis=1) == 127).all()
    back = features.dequantize(q, scale)
    assert (np.abs(back - v) <= scale[:, None] / 2 + 1e-7).all()
    assert scale[5] == 1 and not q[5].any() and not back[5].any()


def test_pool_is_the_normalized_mean_of_token_rows_and_zero_for_no_tokens():
    # All rows but the three below are 1s, so a [CLS] or [SEP] in the mean would show.
    q, scale = np.ones((12, 4), dtype=np.int8), np.ones(12, dtype=np.float32)
    q[4], scale[4] = [5, 3, 0, 1], 0.125         # the: [0.625, 0.375, 0, 0.125]
    q[5], scale[5] = [2, -6, 0, 14], 0.0625      # cat: [0.125, -0.375, 0, 0.875]
    q[6], scale[6] = [-5, -3, 0, -1], 0.125      # sat: minus the
    embedder = features.Embedder(TOKENIZER_JSON, q, scale)
    assert embedder.ids("the cat") == [4, 5]
    # The mean is [0.375, 0, 0, 0.5], of length 0.625.
    np.testing.assert_allclose(embedder.pool(["the cat"]), [0.6, 0, 0, 0.8], rtol=0, atol=1e-15)
    # The mean runs over tokens, not texts: "the cat" and "cat" pool as "the cat cat".
    np.testing.assert_allclose(embedder.pool(["the cat", "cat"]), embedder.pool(["the cat cat"]), rtol=0, atol=1e-15)
    # No tokens, or tokens whose rows cancel.
    for texts in ([""], [], ["", " "], ["the sat"]):
        pooled = embedder.pool(texts)
        assert pooled.shape == (4,) and not np.isnan(pooled).any() and not pooled.any()


def test_an_unknown_words_unk_row_enters_the_pool():
    # potion-base-8M's [UNK] row is not zero (norm 16.3, against a median row norm of 97.3), so leaving it out would
    # move every pool that holds an unknown word.
    embedder = toy_embedder()
    assert embedder.ids("zebra") == [1] and embedder.ids("the zebra") == [4, 1]          # [UNK] is id 1
    unk, the = features.dequantize(embedder.q[[1, 4]], embedder.scale[[1, 4]])
    np.testing.assert_allclose(embedder.pool(["zebra"]), unk / np.linalg.norm(unk), rtol=0, atol=1e-15)
    mean = (the + unk) / 2
    np.testing.assert_allclose(embedder.pool(["the zebra"]), mean / np.linalg.norm(mean), rtol=0, atol=1e-15)


def test_features_use_the_last_turn_as_target_and_at_most_ten_turns_of_context_cut_as_labelled():
    embedder = toy_embedder()
    long = "on " * 500 + "dog " * 1125           # 6,000 characters
    turns = [("user", "dog dog"), ("assistant", "dogs"), ("user", "a cat"), ("assistant", long)]
    turns += [("user" if n % 2 else "assistant", "cat sat") for n in range(5, 13)]
    turns += [("user", "the mat")]
    assert len(turns) == 13 and len(long) == 6000
    x = features.raw_features(_item(turns), embedder)
    assert x.shape == (2 * D + 2,)
    np.testing.assert_array_equal(x[:D], embedder.pool(["the mat"]))
    # Turns 3 to 12, with the long assistant turn cut at 1,500 characters as the labeller saw it.
    context = ["a cat", long[:1500] + " (truncated)"] + ["cat sat"] * 8
    np.testing.assert_array_equal(x[D:2 * D], embedder.pool(context))
    # Turns 1 and 2, or the rest of the long turn, would each move the context.
    assert not np.allclose(embedder.pool(["dog dog", "dogs"] + context), embedder.pool(context))
    assert not np.allclose(embedder.pool(["a cat", long] + ["cat sat"] * 8), embedder.pool(context))
    # The position counts user turns in the same window: turns 3, 5, 7, 9 and 11, not turn 1.
    assert x[-1] == pytest.approx(math.log1p(5), rel=1e-15)


def test_the_scalars_are_log_words_and_log_user_turns_before():
    embedder = toy_embedder()
    assert features.SCALARS == ("log_words", "log_position")
    item = _item([("user", "a cat"), ("assistant", "on a mat"), ("user", "cats"), ("assistant", "dogs"),
                  ("user", " the cat\n\tsat ")])
    x = features.raw_features(item, embedder)
    np.testing.assert_allclose(x[-2:], [math.log(4), math.log(3)], rtol=1e-15)    # log1p(3), log1p(2)
    first = _item([("user", "the cat sat on a mat")])
    y = features.raw_features(first, embedder)
    np.testing.assert_allclose(y[-2:], [math.log(7), 0], rtol=1e-15)
    assert not y[D:2 * D].any()      # no context: the zero vector
    np.testing.assert_array_equal(features.featurize([item, first], embedder), np.stack([x, y]))


def test_a_long_target_is_pooled_and_its_words_counted_as_the_labeller_saw_it():
    embedder = toy_embedder()
    x = features.raw_features(_item([("user", "cat " * 1250 + "dog " * 250)]), embedder)    # 6,000 characters
    shown = "cat " * 1250 + " (truncated)"
    np.testing.assert_array_equal(x[:D], embedder.pool([shown]))
    assert x[-2] == pytest.approx(math.log1p(1251), rel=1e-15)     # 1,250 cats and "(truncated)"


@pytest.mark.parametrize("turns", [[("user", "a cat"), ("assistant", "a dog")], []], ids=["assistant last", "no turns"])
def test_an_item_that_does_not_end_on_a_user_turn_is_refused(turns):
    with pytest.raises(ValueError, match="last turn"):
        features.raw_features(_item(turns), toy_embedder())


@pytest.mark.parametrize("case", ["a token without a row", "a row without a token", "float vectors", "a scale missing"])
def test_vectors_that_do_not_fit_the_tokenizer_are_refused(case):
    q, scale = features.quantize(VECTORS)
    q, scale, match = {
        "a token without a row": (q[:11], scale[:11], "token ids"),
        "a row without a token": (np.vstack([q, q[:1]]), np.append(scale, scale[:1]), "token ids"),
        "float vectors": (VECTORS, scale, "int8"),
        "a scale missing": (q, scale[:11], "int8"),
    }[case]
    with pytest.raises(ValueError, match=match):
        features.Embedder(TOKENIZER_JSON, q, scale)
