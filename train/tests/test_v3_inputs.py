# test_v3_inputs.py: v3's model input (v3/inputs.py): the three segments of an item, their cut to 160 tokens, the ids
# and token types, and a padded batch. Every test tokenizes with helpers' toy tokenizer, where each toy word is one
# token; nothing is downloaded.
import numpy as np
import pytest
from tokenizers.models import WordPiece

from chatcls.items import Item, Turn
from chatcls.v3 import inputs
from chatcls.v3.inputs import Encoded, Encoder, Segments, segments
from helpers import TOKENS, VOCAB, toy_tokenizer, v3_chat

TOKENIZER_JSON = toy_tokenizer().to_str()
CLS, SEP, PAD, UNK = (VOCAB[token] for token in ("[CLS]", "[SEP]", "[PAD]", "[UNK]"))
THE, CAT, SAT, ON, MAT, A, DOG = (VOCAB[word] for word in ("the", "cat", "sat", "on", "mat", "a", "dog"))


def halves(first: str, second: str, n: int) -> list[str]:
    """n toy words: first for the first half (rounded down), second for the rest. Which end of a segment was kept
    then shows in the words that remain."""
    return [first] * (n // 2) + [second] * (n - n // 2)


def three_segments(t: int, u: int, a: int) -> tuple[Item, list[int], list[int], list[int]]:
    """A chat whose target, previous user message and assistant reply are t, u and a tokens long, and the three
    token lists: target cat then sat, user on then mat, assistant a then dog. With no context at all, an opener."""
    target, user, reply = halves("cat", "sat", t), halves("on", "mat", u), halves("a", "dog", a)
    item = v3_chat(" ".join(user), " ".join(reply), " ".join(target)) if u or a else v3_chat(" ".join(target))
    return item, *([VOCAB[word] for word in words] for words in (target, user, reply))


def split(encoded: Encoded) -> tuple[list[int], list[int], list[int]]:
    """The target, user and assistant ids between [CLS] and the three [SEP]s, checked to be where they belong."""
    ids = list(encoded.input_ids)
    seps = [i for i, token in enumerate(ids) if token == SEP]
    assert ids[:1] == [CLS] and len(seps) == 3 and seps[-1] == len(ids) - 1
    return ids[1:seps[0]], ids[seps[0] + 1:seps[1]], ids[seps[1] + 1:seps[2]]


@pytest.mark.parametrize("lengths, kept", [
    ((10, 200, 200), (10, 73, 73)),
    ((150, 200, 200), (108, 24, 24)),
    ((10, 5, 200), (10, 5, 141)),
    ((10, 200, 0), (10, 146, 0)),
    ((3, 0, 0), (3, 0, 0)),
    ((11, 200, 200), (11, 73, 72)),       # r = 145 is odd: r // 2 gives the token over to U
])
def test_the_segments_fill_160_tokens_in_the_pinned_order(lengths, kept):
    item, target, user, reply = three_segments(*lengths)
    encoded = Encoder(TOKENIZER_JSON).encode(item)
    got = split(encoded)
    assert tuple(map(len, got)) == kept
    assert len(encoded.input_ids) == 4 + sum(kept) <= inputs.MAX_TOKENS
    # The target keeps its first 72 and last 36 tokens, the user's message its start, the assistant's reply its end.
    assert got[0] == (target if len(target) <= 108 else target[:72] + target[-36:])
    assert got[1] == user[:kept[1]]
    assert got[2] == reply[len(reply) - kept[2]:]
    assert encoded.cut == (kept != lengths)


def test_the_segments_never_pass_160_tokens_and_fill_them_when_the_context_allows():
    encoder = Encoder(TOKENIZER_JSON)
    for t in (0, 1, 107, 108, 109, 300):
        for u in (0, 1, 77, 78, 300):
            for a in (0, 1, 77, 78, 300):
                encoded = encoder.encode(three_segments(t, u, a)[0])
                assert len(encoded.input_ids) == min(inputs.MAX_TOKENS, 4 + min(t, 108) + u + a), (t, u, a)
                assert encoded.cut == (len(encoded.input_ids) < 4 + t + u + a), (t, u, a)


def test_the_assistant_tail_is_the_reply_right_before_the_target():
    replied = v3_chat("dog", "a mat", "the cat")
    assert segments(replied) == Segments("the cat", "dog", "a mat")
    # Two user turns in a row: no reply comes right before the target, so A is empty, and U is the nearer one.
    twice = Item("twice", "wildchat", "chatgpt", (Turn("user", "dog"), Turn("assistant", "a mat"),
                                                   Turn("user", "the cat"), Turn("user", "sat on")))
    assert segments(twice) == Segments("sat on", "the cat", "")
    assert Encoder(TOKENIZER_JSON).encode(twice).input_ids == (CLS, SAT, ON, SEP, THE, CAT, SEP, SEP)
    # Two replies in a row: A is only the one right before the target, and U the last user turn before it.
    replies = Item("replies", "wildchat", "chatgpt", (Turn("user", "dog"), Turn("assistant", "a"),
                                                      Turn("assistant", "mat"), Turn("user", "the cat")))
    assert segments(replies) == Segments("the cat", "dog", "mat")
    for turns in [(), (Turn("user", "dog"), Turn("assistant", "a mat"))]:
        with pytest.raises(ValueError, match="last turn"):
            segments(Item("bad", "wildchat", "chatgpt", turns))


def test_ids_hold_cls_and_three_seps_and_the_types_mark_the_target():
    encoded = Encoder(TOKENIZER_JSON).encode(v3_chat("the cat", "a dog", "sat on a mat"))
    assert encoded == Encoded(input_ids=(CLS, SAT, ON, A, MAT, SEP, THE, CAT, SEP, A, DOG, SEP),
                              token_type_ids=(0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1),
                              attention_mask=(1,) * 12, cut=False)


def test_odd_messages_still_give_a_valid_input():
    encoder = Encoder(TOKENIZER_JSON)
    # An empty target, alone and after a reply.
    assert encoder.encode(v3_chat("")) == Encoded((CLS, SEP, SEP, SEP), (0, 0, 1, 1), (1, 1, 1, 1), False)
    assert encoder.encode(v3_chat("the cat", "a dog", "")).input_ids == (CLS, SEP, THE, CAT, SEP, A, DOG, SEP)
    # Emoji the vocabulary lacks: one [UNK] per word.
    assert encoder.encode(v3_chat("\U0001f642\U0001f642 \U0001f389")).input_ids == (CLS, UNK, UNK, SEP, SEP, SEP)
    # A 13-turn chat: only the last user message before the target and the reply right before it are read.
    long_chat = v3_chat(*["sat"] * 10, "on mat", "a dog", "the cat")
    assert len(long_chat.turns) == 13 and long_chat.turns[0].role == "user"
    assert encoder.encode(long_chat).input_ids == (CLS, THE, CAT, SEP, ON, MAT, SEP, A, DOG, SEP)
    # A 6,000-character target is cut where the voters' was (items._shown_text): its first 5,000 characters and
    # " (truncated)", whose three words are [UNK]. Then its first 72 and last 36 tokens are kept, so the words past
    # 5,000 characters ("dog") never reach the model.
    text = "the cat " * 625 + "dog " * 250
    assert len(text) == 6000
    item = v3_chat(text)
    assert segments(item).target == "the cat " * 625 + " (truncated)"
    encoded = encoder.encode(item)
    assert encoded.input_ids == (CLS, *[THE, CAT] * 36, CAT, *[THE, CAT] * 16, UNK, UNK, UNK, SEP, SEP, SEP)
    assert encoded.token_type_ids == (0,) * 110 + (1, 1) and encoded.cut


def test_a_batch_pads_with_the_pad_id_and_masks_it():
    # The toy vocabulary in reverse order, so that [PAD] is 11: padding with zeros would show.
    reversed_vocab = {token: len(TOKENS) - 1 - i for i, token in enumerate(TOKENS)}
    encoder = Encoder(toy_tokenizer(WordPiece(reversed_vocab, unk_token="[UNK]")).to_str())
    assert encoder.special == {"cls": 9, "sep": 8, "pad": 11}
    short, long = v3_chat("the cat"), v3_chat("a dog", "the mat", "sat on")
    one, two = encoder.encode(short), encoder.encode(long)
    assert (len(one.input_ids), len(two.input_ids)) == (6, 10)
    batch = encoder.batch([short, long])
    assert list(batch) == ["input_ids", "attention_mask", "token_type_ids"]
    assert all(array.dtype == np.int64 and array.shape == (2, 10) for array in batch.values())
    assert batch["input_ids"].tolist() == [[*one.input_ids, 11, 11, 11, 11], list(two.input_ids)]
    assert batch["attention_mask"].tolist() == [[1] * 6 + [0] * 4, [1] * 10]
    assert batch["token_type_ids"].tolist() == [[*one.token_type_ids, 0, 0, 0, 0], list(two.token_type_ids)]
    padded = encoder.batch([short, long], pad_to=160)
    assert all(array.dtype == np.int64 and array.shape == (2, 160) for array in padded.values())
    assert (padded["input_ids"][:, 10:] == 11).all() and not padded["attention_mask"][:, 10:].any()
    assert all(np.array_equal(padded[name][:, :10], batch[name]) for name in batch)
    with pytest.raises(ValueError, match="pad_to"):
        encoder.batch([short, long], pad_to=9)


def test_the_encoder_takes_its_special_ids_from_the_vocabulary_and_never_pads_or_truncates_a_segment():
    # A tokenizer.json can switch on padding and truncation, which would cut or pad each segment on its own before the
    # 160-token rule.
    tokenizer = toy_tokenizer()
    tokenizer.enable_truncation(max_length=4)
    tokenizer.enable_padding(length=16, pad_id=VOCAB["[PAD]"], pad_token="[PAD]")
    encoder = Encoder(tokenizer.to_str())
    assert encoder.special == {"cls": CLS, "sep": SEP, "pad": PAD}
    assert encoder.encode(v3_chat("the cat sat on a mat dog")).input_ids == (CLS, THE, CAT, SAT, ON, A, MAT, DOG, SEP,
                                                                           SEP, SEP)
    without_cls = {token: i for i, token in enumerate(token for token in TOKENS if token != "[CLS]")}
    with pytest.raises(ValueError, match=r"\[CLS\]"):
        Encoder(toy_tokenizer(WordPiece(without_cls, unk_token="[UNK]")).to_str())
