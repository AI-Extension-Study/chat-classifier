# test_v3_model_file.py: v3's networks (v3/nets.py), their ONNX export and 8-bit weights (v3/export.py), and model file
# format 2 (v3/model_file.py). The networks are toys: the static net over helpers' 12 vectors, and helpers.toy_bert, a
# BERT of 2 layers and hidden size 32. Nothing is downloaded; conftest.py points CHATCLS_DATA and CHATCLS_REPORTS at
# temporary folders. The two main exports are made once per module, since each takes about a second.
import copy
import hashlib
import json
import struct

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, numpy_helper
from torch import nn

from chatcls import features, store
from chatcls.v3 import export, model_file, nets
from chatcls.v3.inputs import Encoder
from chatcls.v3.labels import COMMERCIAL, MAIN_LABELS
from chatcls.v3.model_file import INPUTS, OUTPUTS
from helpers import VECTORS, VOCAB, toy_bert, toy_tokenizer, v3_chat

TOKENIZER_JSON = toy_tokenizer().to_str()
ENCODER = Encoder(TOKENIZER_JSON)
META = {"base": "toy/base", "base_revision": "r1", "tokenizer_json": TOKENIZER_JSON}
SEED = 20261204
ITEMS = [
    v3_chat("the cat sat on a mat"),
    v3_chat("a dog", "the dogs sat on a mat", "cats", "a cat sat", "the dog sat"),
    v3_chat("dog", "a mat", ""),
    v3_chat("mat mat mat mat"),
    v3_chat("the cat", "sat on the mat", "a dog sat on a cat"),
    v3_chat("dogs dogs", "the", "on on on a"),
    v3_chat("sat"),
]


def seeded(make, seed: int = SEED):
    """make() with torch's generator seeded, and the generator left as it was."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return make()


def static_net(seed: int = SEED) -> nets.StaticNet:
    """The static net over the toy vectors, its rows moved a little, as training moves them."""
    def make():
        net = nets.StaticNet(VECTORS, ENCODER.special.values())
        with torch.no_grad():
            net.embedding.weight.add_(0.05 * torch.randn_like(net.embedding.weight))
        return net
    return seeded(make, seed)


@pytest.fixture(scope="module")
def static():
    """The static net, its 8-bit module, and that module's ONNX bytes."""
    net = static_net()
    quantized = net.quantized()
    return net, quantized, export.to_onnx(quantized)


@pytest.fixture(scope="module")
def bert():
    """The toy BERT's net in eval mode, its ONNX bytes, and those bytes quantized."""
    net = seeded(lambda: nets.TransformerNet(toy_bert())).eval()
    float_bytes = export.to_onnx(net)
    return net, float_bytes, export.quantize(float_bytes)


def tensors(feeds: dict) -> list[torch.Tensor]:
    return [torch.from_numpy(feeds[name]) for name in INPUTS]


def session(onnx_bytes: bytes, level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC) -> ort.InferenceSession:
    """An onnxruntime session at basic graph optimization by default, as model files and onnxruntime-web run."""
    options = ort.SessionOptions()
    options.graph_optimization_level = level
    return ort.InferenceSession(onnx_bytes, options, providers=["CPUExecutionProvider"])


def run(onnx_bytes: bytes, feeds: dict) -> list[np.ndarray]:
    return session(onnx_bytes).run(list(OUTPUTS), feeds)


def softmax(z) -> np.ndarray:
    z = np.asarray(z, np.float64)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def opset(model: onnx.ModelProto) -> int:
    return {entry.domain: entry.version for entry in model.opset_import}[""]


def write(path, onnx_bytes: bytes, **changes):
    """onnx_bytes as candidate A of version 3 over the toy tokenizer, with changes to write_model's arguments."""
    args = {"version": 3, "candidate": "A", **META, "onnx_bytes": onnx_bytes}
    return model_file.write_model(path, **(args | changes))


def seal(body: bytes) -> bytes:
    return body + hashlib.sha256(body).digest()


def header_of(data: bytes) -> dict:
    n = struct.unpack_from("<I", data, 8)[0]
    return json.loads(data[12:12 + n])


def reseal(data: bytes, header: dict | None = None, payload: bytes | None = None, magic: bytes | None = None) -> bytes:
    """data with its magic, header or payload replaced, padded and sealed again as write_model does, so that the
    change is all that differs."""
    n = struct.unpack_from("<I", data, 8)[0]
    blob = json.dumps(header_of(data) if header is None else header, ensure_ascii=False).encode("utf-8")
    blob += b" " * (-(12 + len(blob)) % 8)
    return seal((magic or data[:8]) + struct.pack("<I", len(blob)) + blob
                + (data[12 + n:-32] if payload is None else payload))


def edited(onnx_bytes: bytes, edit) -> bytes:
    model = onnx.load_model_from_string(onnx_bytes)
    edit(model)
    return model.SerializeToString()


def renamed(onnx_bytes: bytes, old: str, new: str) -> bytes:
    """onnx_bytes with the graph's input or output old called new, in the nodes that read or write it too."""
    def edit(model):
        for value in [*model.graph.input, *model.graph.output]:
            if value.name == old:
                value.name = new
        for node in model.graph.node:
            node.input[:] = [new if name == old else name for name in node.input]
            node.output[:] = [new if name == old else name for name in node.output]
    return edited(onnx_bytes, edit)


def swapped_inputs(onnx_bytes: bytes) -> bytes:
    """onnx_bytes with its last two inputs in the other order, each still named as before."""
    def edit(model):
        first, second, third = (copy.deepcopy(value) for value in model.graph.input)
        del model.graph.input[:]
        model.graph.input.extend([first, third, second])
    return edited(onnx_bytes, edit)


# The networks

def test_the_static_net_pools_target_and_context_apart_without_special_tokens():
    net = nets.StaticNet(VECTORS, ENCODER.special.values())
    # In a batch with a longer chat, so that it is padded.
    batch = tensors(ENCODER.batch([v3_chat("on", "mat", "cat sat"),
                                   v3_chat("the dog", "a mat on the mat", "the cat sat on a mat")]))
    with torch.no_grad():
        pooled = net.pool(*batch)
    # The rows of cat and sat (5 and 6) average to (-2, -1, 0, 1) / 8 and those of on and mat (7 and 8) to
    # (6, 7, 8, 9) / 8; each half is its mean over its norm. [CLS], the [SEP]s and the padding count nowhere.
    expected = np.concatenate([np.array([-2, -1, 0, 1]) / np.sqrt(6), np.array([6, 7, 8, 9]) / np.sqrt(230)])
    np.testing.assert_allclose(pooled[0].numpy(), expected, rtol=0, atol=1e-6)
    # A word under a zero mask counts nowhere either: dog, as a context token, in the first chat's padding.
    ids, mask, types = (tensor.clone() for tensor in batch)
    assert mask[0, -1] == 0
    ids[0, -1], types[0, -1] = VOCAB["dog"], 1
    with torch.no_grad():
        assert torch.equal(net.pool(ids, mask, types)[0], pooled[0])
        mask[0, -1] = 1
        assert not torch.allclose(net.pool(ids, mask, types)[0, 4:], pooled[0, 4:])
        main, commercial = net(*batch)
    # A linear layer per head on the pooled vector.
    assert main.shape == (2, len(MAIN_LABELS)) and commercial.shape == (2, len(COMMERCIAL))
    torch.testing.assert_close(main, pooled @ net.main.weight.T + net.main.bias)
    torch.testing.assert_close(commercial, pooled @ net.commercial.weight.T + net.commercial.bias)


def test_an_empty_segment_pools_to_zero():
    net = static_net()
    # Nothing at all; a target with no context; an empty target after a user message.
    batch = tensors(ENCODER.batch([v3_chat(""), v3_chat("the cat"), v3_chat("a dog", "", "")]))
    for module in (net, net.quantized()):
        pooled = module.pool(*batch)
        assert torch.isfinite(pooled).all()
        assert not pooled[0].any() and not pooled[1, 4:].any() and not pooled[2, :4].any()
        norms = torch.linalg.vector_norm(torch.stack([pooled[1, :4], pooled[2, 4:]]), dim=-1)
        torch.testing.assert_close(norms, torch.ones(2))
    # Training through an empty segment gives zero gradients there, not NaN.
    main, commercial = net(*batch)
    (main.sum() + commercial.sum()).backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in net.parameters())
    torch.testing.assert_close(main[0], net.main.bias)


def test_the_transformer_net_pools_the_last_hidden_states_over_the_mask():
    net = seeded(lambda: nets.TransformerNet(toy_bert())).eval()
    assert net.dropout.p == 0.1
    ids, mask, types = tensors(ENCODER.batch(ITEMS))
    assert not mask.all()       # the shorter chats are padded
    with torch.no_grad():
        main, commercial = net(ids, mask, types)
        hidden = net.encoder(input_ids=ids, attention_mask=mask, token_type_ids=types).last_hidden_state
    # Each chat's pooled vector is the mean of its unpadded positions' last hidden states, [CLS] and [SEP]s included.
    pooled = torch.stack([hidden[row, mask[row] == 1].mean(0) for row in range(len(ITEMS))])
    torch.testing.assert_close(main, pooled @ net.main.weight.T + net.main.bias)
    torch.testing.assert_close(commercial, pooled @ net.commercial.weight.T + net.commercial.bias)


# The export and 8-bit weights

def test_the_static_net_exports_with_int8_rows_and_matches_its_quantized_torch_module(static):
    net, quantized, onnx_bytes = static
    model = onnx.load_model_from_string(onnx_bytes)
    assert opset(model) == export.OPSET == 17
    # The trained rows as features.quantize gives them: int8 rows and a float32 scale per row.
    q, scale = features.quantize(net.embedding.weight.detach().numpy())
    assert not np.array_equal(q, features.quantize(VECTORS)[0])
    tables = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    rows = [name for name, table in tables.items() if table.dtype == np.int8]
    scales = [name for name, table in tables.items() if table.dtype == np.float32 and table.size == len(VECTORS)]
    assert len(rows) == 1 and np.array_equal(tables[rows[0]], q)
    assert len(scales) == 1 and np.array_equal(tables[scales[0]].reshape(-1), scale)
    assert not [name for name, table in tables.items() if table.dtype != np.int8 and table.size == VECTORS.size]
    # Gathered per token: each table is read by one Gather of input_ids, so the graph never dequantizes the matrix.
    for name in rows + scales:
        assert [(node.op_type, list(node.input)) for node in model.graph.node if name in node.input] == [
            ("Gather", [name, "input_ids"])]
    # onnxruntime gives the quantized torch module's probabilities, at any batch and sequence length.
    for items, pad_to in ((ITEMS, None), (ITEMS[:1], None), (ITEMS, 160)):
        feeds = ENCODER.batch(items, pad_to)
        with torch.no_grad():
            want = quantized(*tensors(feeds))
        for got, expected in zip(run(onnx_bytes, feeds), want):
            np.testing.assert_allclose(softmax(got), softmax(expected.numpy()), rtol=0, atol=1e-5)


def test_a_toy_bert_exports_and_quantizes_to_8_bits(bert):
    net, float_bytes, quantized_bytes = bert
    float_model, quantized_model = (onnx.load_model_from_string(data) for data in (float_bytes, quantized_bytes))
    assert opset(float_model) == opset(quantized_model) == export.OPSET
    # The float graph computes what the torch net does, and honours the mask: a chat alone and padded in a batch
    # get the same logits.
    feeds = ENCODER.batch(ITEMS)
    with torch.no_grad():
        want = net(*tensors(feeds))
    float_out = run(float_bytes, feeds)
    for got, expected in zip(float_out, want):
        np.testing.assert_allclose(got, expected.numpy(), rtol=0, atol=1e-5)
    for got, batched in zip(run(float_bytes, ENCODER.batch(ITEMS[:1])), float_out):
        np.testing.assert_allclose(got[0], batched[0], rtol=0, atol=1e-5)
    # After quantize, every weight a MatMul or Gemm reads is int8: a MatMulInteger per linear layer, the heads'
    # included.
    initializers = {init.name: init for init in quantized_model.graph.initializer}
    nodes = quantized_model.graph.node
    read = [initializers[name] for node in nodes if node.op_type in ("MatMul", "MatMulInteger", "Gemm")
            for name in node.input if name in initializers]
    assert read and {TensorProto.DataType.Name(init.data_type) for init in read} == {"INT8"}
    linear = sum(isinstance(module, nn.Linear) for module in net.modules())
    assert linear == 14 and [node.op_type for node in nodes].count("MatMulInteger") == linear
    # The word embedding too: the Gather of input_ids reads an int8 [12, 32] table, and no float copy of it is left.
    (gather,) = [node for node in nodes if node.op_type == "Gather" and node.input[1] == "input_ids"]
    table = initializers[gather.input[0]]
    assert (TensorProto.DataType.Name(table.data_type), list(table.dims)) == ("INT8", [12, 32])
    assert [init.name for init in initializers.values() if list(init.dims) == [12, 32]] == [table.name]
    # onnxruntime runs it, at any batch and sequence length, and gives nearly the float graph's probabilities.
    for items, pad_to in ((ITEMS, None), (ITEMS[:1], 160)):
        feeds = ENCODER.batch(items, pad_to)
        for got, expected in zip(run(quantized_bytes, feeds), run(float_bytes, feeds)):
            assert got.shape == expected.shape and got.dtype == np.float32
            np.testing.assert_allclose(softmax(got), softmax(expected), rtol=0, atol=0.01)
    assert len(quantized_bytes) < len(float_bytes) / 2


class _Normalized(nn.Module):
    """Logits through torch's L2 norm, which the exporter writes as ReduceL2 at opset 18 and cannot bring to 17."""

    def __init__(self):
        super().__init__()
        self.main, self.commercial = nn.Linear(1, len(MAIN_LABELS)), nn.Linear(1, len(COMMERCIAL))

    def forward(self, input_ids, attention_mask, token_type_ids):
        x = nn.functional.normalize((input_ids + attention_mask + token_type_ids).float(), dim=-1).sum(-1, keepdim=True)
        return self.main(x), self.commercial(x)


def test_an_export_that_misses_opset_17_is_refused_and_the_net_is_left_as_it_was():
    net = _Normalized().train()
    with pytest.raises(ValueError, match="wrote opset 18, not 17"):
        export.to_onnx(net)
    assert net.training


def test_a_graph_that_onnxs_checker_refuses_is_refused(monkeypatch, static):
    check_model = onnx.checker.check_model

    def check_a_broken_copy(model, full_check=False):
        # What a failed down-conversion can leave at opset 17: a node with an attribute its op does not have there.
        broken = copy.deepcopy(model)
        next(node for node in broken.graph.node if node.op_type == "ReduceSum").attribute.append(
            onnx.helper.make_attribute("noop_with_empty_axes_typo", 1))
        check_model(broken, full_check=full_check)

    monkeypatch.setattr(onnx.checker, "check_model", check_a_broken_copy)
    with pytest.raises(ValueError, match="onnx's checker refuses") as refused:
        export.to_onnx(static[1])
    assert "Unrecognized attribute" in str(refused.value) and "wrote opset" not in str(refused.value)


class _WeightFirst(nn.Module):
    """A MatMul whose constant weight is its first input. onnxruntime's dynamic quantization quantizes only a
    MatMul's second input, so this weight stays float."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(len(MAIN_LABELS), 3))
        self.commercial = nn.Linear(3, len(COMMERCIAL))

    def forward(self, input_ids, attention_mask, token_type_ids):
        x = torch.stack([input_ids.sum(1), attention_mask.sum(1), token_type_ids.sum(1)]).float()     # [3, batch]
        return (self.weight @ x).T, self.commercial(x.T)


def test_quantize_refuses_to_leave_a_float_weight():
    with pytest.raises(ValueError, match="left float weights: weight$"):
        export.quantize(export.to_onnx(_WeightFirst()))


def test_quantize_refuses_a_graph_that_already_holds_8_bit_weights(static, bert):
    # A's graph: run through quantize, its per-row float32 scales, a table a Gather reads, would become one 8-bit
    # table with a single scale, and nothing would say so. And B's graph quantized a second time.
    for onnx_bytes in (static[2], bert[2]):
        with pytest.raises(ValueError, match="already holds 8-bit"):
            export.quantize(onnx_bytes)


# Model file format 2

@pytest.mark.parametrize("candidate", ["A", "B"])
def test_a_written_file_reads_back_and_predicts_as_onnxruntime_does(tmp_path, static, bert, candidate):
    onnx_bytes = (static if candidate == "A" else bert)[2]
    path = write(tmp_path / "m.bin", onnx_bytes, candidate=candidate)
    data = path.read_bytes()
    model = model_file.read_model(path)
    # The sha256 and size of the bytes read, which evaluation reports.
    assert (model.sha256, model.size) == (hashlib.sha256(data).hexdigest(), len(data))
    assert model.onnx_bytes == onnx_bytes and model.header["candidate"] == candidate
    assert model.encoder.special == {"cls": VOCAB["[CLS]"], "sep": VOCAB["[SEP]"], "pad": VOCAB["[PAD]"]}
    predictions = model.predict(ITEMS, batch_size=3)
    assert len(predictions) == len(ITEMS)
    # A's graph runs batch_size chats at a time. B's quantizes its activations as it runs, so each chat runs alone.
    size = 3 if candidate == "A" else 1
    for start in range(0, len(ITEMS), size):
        main, commercial = run(onnx_bytes, ENCODER.batch(ITEMS[start:start + size]))
        for prediction, z_main, z_commercial in zip(predictions[start:start + size], main, commercial):
            p_main, p_commercial = softmax(z_main), softmax(z_commercial)
            assert prediction.main == MAIN_LABELS[int(np.argmax(p_main))]
            np.testing.assert_allclose(prediction.main_probs, p_main, rtol=0, atol=1e-12)
            assert prediction.commercial == bool(p_commercial[1] > p_commercial[0])
            assert prediction.commercial_prob == pytest.approx(p_commercial[1], abs=1e-12)
    assert len({prediction.main for prediction in predictions}) > 1      # the chats do not all get one label
    assert model.predict([]) == []


def exact(predictions) -> list[tuple]:
    """predictions as plain values, so that == compares them exactly."""
    return [(p.main, p.main_probs.tolist(), p.commercial, p.commercial_prob) for p in predictions]


def test_a_read_model_runs_onnxruntime_at_basic_graph_optimization(tmp_path, static, bert):
    # At onnxruntime's default (all), its CPU provider fuses B's and C's 8-bit ops (MatMulIntegerToFloat,
    # DynamicQuantizeMatMul) and onnxruntime-web runs them one by one, so the two gave other probabilities (design:
    # Basic graph optimization). At basic neither fuses them.
    basic_level, full = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for candidate, onnx_bytes in (("A", static[2]), ("B", bert[2])):
        model = model_file.read_model(write(tmp_path / f"{candidate}.bin", onnx_bytes, candidate=candidate))
        predictions = model.predict(ITEMS)
        assert model._session.get_session_options().graph_optimization_level == basic_level
        if candidate == "B":
            # The probabilities are an explicitly basic session's, each chat alone, and not the default session's.
            basic, everything = session(onnx_bytes), session(onnx_bytes, full)
            alone = [ENCODER.batch([item]) for item in ITEMS]
            at_basic = [softmax(basic.run(list(OUTPUTS), feeds)[0][0]) for feeds in alone]
            at_all = [softmax(everything.run(list(OUTPUTS), feeds)[0][0]) for feeds in alone]
            assert [p.main_probs.tolist() for p in predictions] == [p.tolist() for p in at_basic]
            assert [p.main_probs.tolist() for p in predictions] != [p.tolist() for p in at_all]


def test_a_graph_that_quantizes_as_it_runs_labels_each_item_alone_and_unpadded(tmp_path, monkeypatch, static, bert):
    a = model_file.read_model(write(tmp_path / "a.bin", static[2]))
    b = model_file.read_model(write(tmp_path / "b.bin", bert[2], candidate="B"))
    assert (a.quantizes_at_run_time, b.quantizes_at_run_time) == (False, True)
    # Why: B's graph scales its activations per run, over the whole batch and its padding, so batched, the same chats
    # get other probabilities than alone.
    batched = softmax(run(bert[2], ENCODER.batch(ITEMS))[0])
    alone = np.concatenate([softmax(run(bert[2], ENCODER.batch([item]))[0]) for item in ITEMS])
    assert not np.array_equal(batched, alone)
    # So a chat's labels and probabilities are those it gets alone, whatever else is predicted with it and in whatever
    # order. A's graph gives the same batched as alone.
    for model in (a, b):
        together = exact(model.predict(ITEMS))
        assert together == exact([model.predict([item])[0] for item in ITEMS])
        assert together == exact(model.predict(ITEMS[::-1]))[::-1]
    # B runs one chat per run, unpadded, whatever batch_size says; A runs batch_size chats at a time.
    for model, runs in ((b, [1] * len(ITEMS)), (a, [3, 3, 1])):
        calls = []

        def recording(items, pad_to=None, batch=model.encoder.batch):
            calls.append((len(items), pad_to))
            return batch(items, pad_to)

        monkeypatch.setattr(model.encoder, "batch", recording)
        model.predict(ITEMS, batch_size=3)
        assert calls == [(n, None) for n in runs]


def test_a_tie_goes_to_the_first_label(tmp_path):
    net = static_net()
    with torch.no_grad():
        for head in (net.main, net.commercial):
            head.weight.zero_()
            head.bias.zero_()
    predictions = model_file.read_model(write(tmp_path / "m.bin", export.to_onnx(net.quantized()))).predict(ITEMS)
    assert len(predictions) == len(ITEMS)
    for prediction in predictions:
        assert (prediction.main, prediction.commercial) == (MAIN_LABELS[0], False)
        np.testing.assert_array_equal(prediction.main_probs, np.full(len(MAIN_LABELS), 0.2))
        assert prediction.commercial_prob == 0.5


def test_a_changed_byte_is_refused(tmp_path, static):
    path = write(tmp_path / "m.bin", static[2])
    data = path.read_bytes()
    before = model_file.read_model(path).predict(ITEMS[:1])[0].main_probs
    # An edit that keeps the header valid: "cat" in the tokenizer's vocabulary becomes "cot". Sealed again, it reads
    # as a model that predicts otherwise, so only the trailer stops it.
    old, new = b'\\"cat\\"', b'\\"cot\\"'
    assert data.count(old) == 1
    edit = data.replace(old, new)
    path.write_bytes(seal(edit[:-32]))
    assert not np.allclose(model_file.read_model(path).predict(ITEMS[:1])[0].main_probs, before)
    # Every byte after the magic flipped, one at a time (the header's length, the header with its padding, the ONNX
    # payload, the trailer), the edit as it is, a byte cut and a byte added.
    flips = (data[:i] + bytes([data[i] ^ 1]) + data[i + 1:] for i in range(8, len(data)))
    for case in [*flips, edit, data[:-1], data + b"\0"]:
        path.write_bytes(case)
        with pytest.raises(ValueError, match="sha256"):
            model_file.read_model(path)


def test_the_header_holds_the_labels_and_the_input_rule(tmp_path, static):
    onnx_bytes = static[2]
    path = write(tmp_path / "m.bin", onnx_bytes, base="minishlab/potion-base-8M", base_revision="abc123")
    data = path.read_bytes()
    assert (model_file.MAGIC, model_file.FORMAT, model_file.INPUTS, model_file.OUTPUTS) == (
        b"CHATCLS\x02", 2, ("input_ids", "attention_mask", "token_type_ids"), ("main_logits", "commercial_logits"))
    assert data[:8] == b"CHATCLS\x02"
    n = int.from_bytes(data[8:12], "little")
    text = data[12:12 + n].decode("utf-8")
    # The JSON, then spaces up to the payload, which starts at a multiple of 8; the last 32 bytes are the trailer.
    assert text.rstrip(" ").endswith("}") and (12 + n) % 8 == 0
    header, payload, trailer = json.loads(text), data[12 + n:-32], data[-32:]
    assert list(header) == ["format", "classifier_version", "candidate", "base", "base_revision", "max_tokens", "input",
                            "labels", "onnx", "special", "tokenizer"]
    assert header == {
        "format": 2, "classifier_version": 3, "candidate": "A", "base": "minishlab/potion-base-8M",
        "base_revision": "abc123", "max_tokens": 160,
        "input": {"target_head": 72, "target_tail": 36, "user_cut": 5000, "assistant_cut": 1500},
        "labels": {"main": ["social_other", "make_change", "navigational", "fact_lookup", "explanation_advice"],
                   "commercial": ["no", "yes"]},
        "onnx": {"inputs": ["input_ids", "attention_mask", "token_type_ids"],
                 "outputs": ["main_logits", "commercial_logits"],
                 "sha256": hashlib.sha256(onnx_bytes).hexdigest(), "bytes": len(onnx_bytes)},
        "special": {"cls": 2, "sep": 3, "pad": 0},
        "tokenizer": TOKENIZER_JSON}
    assert payload == onnx_bytes and trailer == hashlib.sha256(data[:-32]).digest()
    assert model_file.read_model(path).header == header
    # Whatever the header's length, the payload starts at a multiple of 8: every padding from 0 to 7 occurs.
    paddings = []
    for extra in range(8):
        data = write(tmp_path / f"m{extra}.bin", onnx_bytes, base="toy" + "s" * extra).read_bytes()
        n = int.from_bytes(data[8:12], "little")
        text = data[12:12 + n].decode("utf-8")
        assert (12 + n) % 8 == 0 and data[12 + n:-32] == onnx_bytes
        paddings.append(len(text) - len(text.rstrip(" ")))
    assert sorted(paddings) == list(range(8))


REFUSED_HEADERS = {
    # case: (the header changed, what the error names)
    "format 1": (lambda header: header | {"format": 1}, "format"),
    "a key missing": (lambda header: {k: v for k, v in header.items() if k != "special"}, "keys"),
    "a key more": (lambda header: header | {"dims": 4}, "keys"),
    "128 tokens": (lambda header: header | {"max_tokens": 128}, "max_tokens"),
    "another target cut": (lambda header: header | {"input": header["input"] | {"target_head": 64, "target_tail": 44}},
                           "input"),
    "another user cut": (lambda header: header | {"input": header["input"] | {"user_cut": 4000}}, "input"),
    "the labels sorted": (lambda header: header | {"labels": {"main": sorted(MAIN_LABELS),
                                                              "commercial": ["no", "yes"]}}, "labels"),
    "the flag's labels swapped": (lambda header: header | {"labels": {"main": list(MAIN_LABELS),
                                                                      "commercial": ["yes", "no"]}}, "labels"),
    "BERT's special ids": (lambda header: header | {"special": {"cls": 101, "sep": 102, "pad": 0}}, "special"),
    "another payload hash": (lambda header: header | {"onnx": header["onnx"] | {"sha256": "0" * 64}}, "payload"),
    "another payload size": (lambda header: header | {"onnx": header["onnx"] | {"bytes": header["onnx"]["bytes"] - 1}},
                             "payload"),
    "other input names": (lambda header: header | {"onnx": header["onnx"] | {"inputs": list(INPUTS[:2])}}, "inputs"),
    "candidate D": (lambda header: header | {"candidate": "D"}, "candidate"),
    "version 0": (lambda header: header | {"classifier_version": 0}, "version"),
}


@pytest.mark.parametrize("change, match", REFUSED_HEADERS.values(), ids=REFUSED_HEADERS.keys())
def test_a_resealed_file_with_another_header_is_refused(tmp_path, static, change, match):
    path = write(tmp_path / "m.bin", static[2])
    path.write_bytes(reseal(path.read_bytes(), header=change(header_of(path.read_bytes()))))
    with pytest.raises(ValueError, match=match):
        model_file.read_model(path)


def test_a_resealed_file_with_another_magic_or_graph_is_refused(tmp_path, static):
    path = write(tmp_path / "m.bin", static[2])
    data = path.read_bytes()
    other = renamed(static[2], "token_type_ids", "segment_ids")
    header = header_of(data)
    header["onnx"] |= {"sha256": hashlib.sha256(other).hexdigest(), "bytes": len(other)}
    for case, match in [(reseal(data, magic=b"CHATCLS\x01"), "magic"), (b"", "magic"), (data[:43], "too short"),
                        (reseal(data, header=header, payload=other), "inputs")]:
        path.write_bytes(case)
        with pytest.raises(ValueError, match=match):
            model_file.read_model(path)


def test_a_file_over_30_mb_or_with_other_names_is_refused(monkeypatch, static):
    onnx_bytes = static[2]
    models = store.data_dir() / "models"
    assert model_file.MAX_BYTES == 30_000_000
    size = len(write(store.data_dir() / "scratch.bin", onnx_bytes).read_bytes())
    monkeypatch.setattr(model_file, "MAX_BYTES", size - 1)
    with pytest.raises(ValueError, match=f"{size:,} bytes"):
        export.write_candidate(3, "A", onnx_bytes, **META)
    assert not models.exists() or not list(models.iterdir())
    monkeypatch.setattr(model_file, "MAX_BYTES", size)
    assert len(export.write_candidate(3, "A", onnx_bytes, **META).read_bytes()) == size
    # Graphs whose inputs or outputs are not the header's, and bytes that hold no graph.
    wide = static_net()
    wide.main = nn.Linear(2 * VECTORS.shape[1], 4)
    cases = {
        "an input renamed": (renamed(onnx_bytes, "token_type_ids", "segment_ids"), "inputs"),
        "inputs in another order": (swapped_inputs(onnx_bytes), "inputs"),
        "an output renamed": (renamed(onnx_bytes, "commercial_logits", "flag_logits"), "outputs"),
        "four main logits": (export.to_onnx(wide.quantized()), "main_logits"),
        "not ONNX": (b"not an onnx graph", "ONNX"),
    }
    for case, (bad, match) in cases.items():
        with pytest.raises(ValueError, match=match):
            export.write_candidate(3, "B", bad, **META)
    assert sorted(path.name for path in models.iterdir()) == ["v3-candidate-A.bin"]


def test_a_candidate_is_never_rewritten_with_other_bytes_or_after_v3_is_recorded(static, bert):
    a_bytes, b_bytes = static[2], bert[2]
    other = export.to_onnx(static_net(seed=SEED + 1).quantized())
    models = store.data_dir() / "models"
    path = export.write_candidate(3, "A", a_bytes, **META)
    assert path == models / "v3-candidate-A.bin"
    data = path.read_bytes()
    assert model_file.read_model(path).header["classifier_version"] == 3
    assert export.write_candidate(3, "A", a_bytes, **META) == path and path.read_bytes() == data     # the same again
    # Other bytes for candidate A of version 3, from other weights or another revision of the base: refused, and the
    # file stays.
    for onnx_bytes, meta in ((other, META), (a_bytes, META | {"base_revision": "r2"})):
        with pytest.raises(ValueError, match="v3-candidate-A.bin holds") as refused:
            export.write_candidate(3, "A", onnx_bytes, **meta)
        assert "version 4" in str(refused.value) and "delete" in str(refused.value)
        assert path.read_bytes() == data
    assert export.write_candidate(3, "B", b_bytes, **META) == models / "v3-candidate-B.bin"
    # Once evaluation records version 3 in reports/v3/metrics.json, which git keeps, no candidate of version 3 is
    # written again, not even with the bytes it already has.
    record = store.reports_dir() / "v3" / "metrics.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"model": {"sha256": hashlib.sha256(data).hexdigest()}}), encoding="utf-8")
    for candidate, onnx_bytes in (("A", a_bytes), ("C", b_bytes)):
        with pytest.raises(ValueError, match="version 3 is recorded") as refused:
            export.write_candidate(3, candidate, onnx_bytes, **META)
        assert "version 4" in str(refused.value)
    assert export.write_candidate(4, "A", other, **META) == models / "v4-candidate-A.bin"
    for version in (0, -1, True, 3.0, "3"):
        with pytest.raises(ValueError, match="whole number from 1"):
            export.write_candidate(version, "C", b_bytes, **META)
    for candidate in ("D", "a", "", "../A"):
        with pytest.raises(ValueError, match="candidate"):
            export.write_candidate(4, candidate, b_bytes, **META)
    assert sorted(path.name for path in models.iterdir()) == ["v3-candidate-A.bin", "v3-candidate-B.bin",
                                                               "v4-candidate-A.bin"]
