"""The model file, format 2: one of v3's candidates as an 8-bit ONNX graph and the base's tokenizer, in v1's container
(chatcls/model_file.py).

Training writes it (export.write_candidate, through write_model), evaluation and the benchmark read it (read_model),
and the TypeScript package will read the same bytes, so this module is the reference for both:

    bytes 0 to 7     MAGIC
    bytes 8 to 11    n, the header's length in bytes with its padding, uint32 little-endian
    the next n       the header: UTF-8 JSON, then 0 to 7 spaces, so that the payload starts at a multiple of 8
    then             the payload: the ONNX graph, with its 8-bit weights
    the last 32      the trailer: the SHA-256 digest of every byte before it

The reader checks the trailer before it reads anything else, so a change to any byte of the header or the payload is
refused.

The header's keys, in order: format (2); classifier_version; candidate (A, B or C); base and base_revision (the base
trained from and its revision); max_tokens (160); input (target_head, target_tail, user_cut and assistant_cut, the
rule of inputs.py); labels (main, MAIN_LABELS, and commercial, no and yes, each in the order of its logits); onnx
(inputs and outputs, the graph's names, and the payload's sha256 and bytes); special (the ids of [CLS], [SEP] and
[PAD], inputs.Encoder.special); tokenizer (tokenizer.json's text, as one string).

The graph's inputs are INPUTS, int64 [batch, seq], from inputs.Encoder.batch; its outputs OUTPUTS, float32
[batch, 5] and [batch, 2]. A head's probabilities are the softmax of its logits, in float64 here, and its label is the
most probable, the first one on a tie. A graph with a DynamicQuantizeLinear node (B's and C's) scales its activations
per run, so it is run on one message at a time, unpadded: batched or padded, a message can get other probabilities.
onnxruntime runs the graph at basic graph optimization (GRAPH_OPTIMIZATION), as the extension runs onnxruntime-web: at
higher levels onnxruntime's CPU provider fuses B's and C's 8-bit ops into kernels that onnxruntime-web does not run,
and the probabilities differ (design: Basic graph optimization).
"""

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import onnx
import onnxruntime as ort
from google.protobuf.message import DecodeError

from chatcls.items import ASSISTANT_CUT, USER_CUT, Item
from chatcls.v3.inputs import MAX_TOKENS, TARGET_HEAD, TARGET_TAIL, Encoder
from chatcls.v3.labels import COMMERCIAL, MAIN_LABELS

MAGIC = b"CHATCLS\x02"
FORMAT = 2
MAX_BYTES = 30_000_000      # the design's budget for the file added to the extension
INPUTS = ("input_ids", "attention_mask", "token_type_ids")
OUTPUTS = ("main_logits", "commercial_logits")
CANDIDATES = ("A", "B", "C")
# The rule inputs.py applies. A file trained on another rule would get other inputs from this code.
INPUT_RULE = {"target_head": TARGET_HEAD, "target_tail": TARGET_TAIL, "user_cut": USER_CUT,
              "assistant_cut": ASSISTANT_CUT}
LABELS = {"main": list(MAIN_LABELS), "commercial": list(COMMERCIAL)}
_WIDTHS = {"main_logits": len(MAIN_LABELS), "commercial_logits": len(COMMERCIAL)}
_KEYS = ("format", "classifier_version", "candidate", "base", "base_revision", "max_tokens", "input", "labels", "onnx",
         "special", "tokenizer")
# The op export.quantize puts before each MatMulInteger: it quantizes a float tensor to uint8 as the graph runs, with
# one scale for the whole tensor, so over every item of a batch and its padding.
_RUN_TIME_QUANTIZER = "DynamicQuantizeLinear"
# The level every session that gives a model's numbers runs at. Above it, onnxruntime fuses B's and C's 8-bit ops
# (MatMulIntegerToFloat, DynamicQuantizeMatMul) and onnxruntime-web does not, so the labels could differ from the
# extension's (2026-12-02: 7 to 12 of 50 on real-size B and C with untrained heads; at basic, none).
GRAPH_OPTIMIZATION = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
_HEADER_START = len(MAGIC) + 4
_ALIGN = 8              # the payload's offset from the file's start is a multiple of this
_TRAILER = 32           # a SHA-256 digest


@dataclass(frozen=True)
class Prediction:
    main: str                   # one of MAIN_LABELS
    main_probs: np.ndarray      # float64 [5], in MAIN_LABELS' order
    commercial: bool
    commercial_prob: float      # the probability of yes


class ModelFile:
    """A model file as read: its header, the sha256 and size of the bytes read, its ONNX payload, the encoder its
    tokenizer gives, whether its graph quantizes activations as it runs (B and C's do), and predictions."""

    def __init__(self, header: dict, onnx_bytes: bytes, sha256: str, size: int, encoder: Encoder,
                 quantizes_at_run_time: bool):
        self.header, self.onnx_bytes, self.sha256, self.size, self.encoder = header, onnx_bytes, sha256, size, encoder
        self.quantizes_at_run_time = quantizes_at_run_time
        self._session = None

    def predict(self, items: Sequence[Item], batch_size: int = 64) -> list[Prediction]:
        """Each item's labels and probabilities, in order, as onnxruntime gives them at GRAPH_OPTIMIZATION.

        The labels that count come from one item per run, unpadded, as the extension labels a message. B and C's
        graphs quantize each MatMul's input to 8 bits as they run, with one scale over the whole tensor, so in a batch
        an item's probabilities would move with the other items and the padding. So a graph that quantizes as it runs
        (quantizes_at_run_time) gets each item alone, whatever batch_size says. A's graph does not, and gives the
        same batched as alone, so it runs batch_size items at a time."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError(f"batch_size {batch_size!r} is not a whole number from 1")
        if self._session is None:
            options = ort.SessionOptions()
            options.graph_optimization_level = GRAPH_OPTIMIZATION
            self._session = ort.InferenceSession(self.onnx_bytes, options, providers=["CPUExecutionProvider"])
        size = 1 if self.quantizes_at_run_time else batch_size
        out = []
        for start in range(0, len(items), size):
            logits = self._session.run(list(OUTPUTS), self.encoder.batch(items[start:start + size]))
            for main, commercial in zip(*logits):
                p_main, p_commercial = _softmax(main), _softmax(commercial)
                out.append(Prediction(MAIN_LABELS[int(np.argmax(p_main))], p_main,
                                      COMMERCIAL[int(np.argmax(p_commercial))] == "yes", float(p_commercial[1])))
        return out


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max())
    return e / e.sum()


def write_model(path: Path, *, version: int, candidate: str, base: str, base_revision: str, tokenizer_json: str,
                onnx_bytes: bytes) -> Path:
    """Write the model file to path, creating its folder, and return path.

    Raises ValueError, before writing anything, for a version that is not a whole number from 1, a candidate other
    than A, B or C, a base or revision that is not a name, a tokenizer without [CLS], [SEP] or [PAD], an ONNX graph
    whose inputs or outputs are not the header's (names, types, the heads' widths), and a file over MAX_BYTES.
    """
    path = Path(path)
    _check_identity(version, candidate, base, base_revision)
    special = Encoder(tokenizer_json).special
    _check_graph(path, onnx_bytes)
    header = {"format": FORMAT, "classifier_version": version, "candidate": candidate, "base": base,
              "base_revision": base_revision, "max_tokens": MAX_TOKENS, "input": INPUT_RULE, "labels": LABELS,
              "onnx": {"inputs": list(INPUTS), "outputs": list(OUTPUTS),
                       "sha256": hashlib.sha256(onnx_bytes).hexdigest(), "bytes": len(onnx_bytes)},
              "special": special, "tokenizer": tokenizer_json}
    blob = json.dumps(header, ensure_ascii=False, allow_nan=False).encode("utf-8")
    blob += b" " * (-(_HEADER_START + len(blob)) % _ALIGN)
    body = MAGIC + struct.pack("<I", len(blob)) + blob + onnx_bytes
    if len(body) + _TRAILER > MAX_BYTES:
        raise ValueError(f"{path.name} would be {len(body) + _TRAILER:,} bytes, over the {MAX_BYTES:,}-byte budget")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body + hashlib.sha256(body).digest())
    return path


def read_model(path: Path) -> ModelFile:
    """The model file at path, read once: its sha256 and size are those of the bytes checked here.

    Raises ValueError for another magic, a file too short for a trailer, a trailer that is not the sha256 of the bytes
    before it, another format, and a header that does not fit the payload, inputs.py's rule, the labels, the tokenizer
    or the graph.
    """
    path = Path(path)
    data = path.read_bytes()
    if data[:len(MAGIC)] != MAGIC:
        raise ValueError(f"{path}: starts {data[:len(MAGIC)]!r}, not with the magic {MAGIC!r}; not a format 2 chat "
                         "classifier model file")
    if len(data) < _HEADER_START + _TRAILER:
        raise ValueError(f"{path}: {len(data)} bytes, too short for the magic, the header's length and the sha256 "
                         "trailer")
    body, trailer = data[:-_TRAILER], data[-_TRAILER:]
    digest = hashlib.sha256(body).digest()
    if digest != trailer:
        raise ValueError(f"{path}: the sha256 of the bytes before the trailer is {digest.hex()}, but the trailer holds "
                         f"{trailer.hex()}; the file changed after it was written")
    (n,) = struct.unpack_from("<I", body, len(MAGIC))
    header = json.loads(body[_HEADER_START:_HEADER_START + n].decode("utf-8"))
    found = header.get("format") if isinstance(header, dict) else None
    if found != FORMAT:
        raise ValueError(f"{path}: format {found!r}; this reader reads format {FORMAT}")
    if set(header) != set(_KEYS):
        raise ValueError(f"{path}: the header's keys are {sorted(header)}, not format 2's {sorted(_KEYS)}")
    payload = body[_HEADER_START + n:]
    encoder = Encoder(header["tokenizer"])
    _check_header(path, header, payload, encoder)
    graph = _check_graph(path, payload)
    return ModelFile(header, payload, hashlib.sha256(data).hexdigest(), len(data), encoder,
                     any(node.op_type == _RUN_TIME_QUANTIZER for node in graph.node))


def _check_identity(version: int, candidate: str, base: str, base_revision: str) -> None:
    """Refuse a header that would not say which model this is. export.write_candidate checks first, since the file's
    name holds the version and the candidate."""
    if type(version) is not int or version < 1:
        raise ValueError(f"version {version!r}: a classifier version is a whole number from 1")
    if candidate not in CANDIDATES:
        raise ValueError(f"candidate {candidate!r}: v3's candidates are {', '.join(CANDIDATES)}")
    for name, value in (("base", base), ("base_revision", base_revision)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} {value!r}: the file names the base it was trained from and its revision")


def _check_header(path: Path, header: dict, payload: bytes, encoder: Encoder) -> None:
    """Refuse a header that does not fit this code, the payload or its own tokenizer (encoder)."""
    _check_identity(header["classifier_version"], header["candidate"], header["base"], header["base_revision"])
    for key, expected in (("max_tokens", MAX_TOKENS), ("input", INPUT_RULE), ("labels", LABELS)):
        if header[key] != expected:
            raise ValueError(f"{path}: the header's {key} is {header[key]!r}, but this code reads {expected!r}")
    graph = header["onnx"] if isinstance(header["onnx"], dict) else {}
    names = {"inputs": list(INPUTS), "outputs": list(OUTPUTS)}
    if {key: graph.get(key) for key in names} != names:
        raise ValueError(f"{path}: the header names the graph's inputs and outputs {header['onnx']}, not {names}")
    found = {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
    if graph != names | found:
        raise ValueError(f"{path}: the header's onnx sha256 and bytes are {graph.get('sha256')!r} and "
                         f"{graph.get('bytes')!r}, but the payload's are {found['sha256']} and {found['bytes']}")
    if header["special"] != encoder.special:
        raise ValueError(f"{path}: the header's special ids are {header['special']}, but its tokenizer's are "
                         f"{encoder.special}")


def _check_graph(path: Path, onnx_bytes: bytes) -> onnx.GraphProto:
    """The ONNX graph of onnx_bytes. Refuses one whose inputs or outputs are not the header's: INPUTS as int64
    [batch, seq], then OUTPUTS as float32 [batch, width], each head as wide as its labels."""
    try:
        graph = onnx.load_model_from_string(onnx_bytes).graph
    except DecodeError as error:
        raise ValueError(f"{path}: the payload is not an ONNX graph ({error})") from error
    inputs, outputs = [value.name for value in graph.input], [value.name for value in graph.output]
    if inputs != list(INPUTS):
        raise ValueError(f"{path}: the ONNX graph's inputs are {inputs}, not {list(INPUTS)}")
    if outputs != list(OUTPUTS):
        raise ValueError(f"{path}: the ONNX graph's outputs are {outputs}, not {list(OUTPUTS)}")
    for value in graph.input:
        elem_type, dims = _type_of(value)
        if elem_type != onnx.TensorProto.INT64 or len(dims) != 2:
            raise ValueError(f"{path}: the ONNX graph's input {value.name} is not int64 [batch, seq]")
    for value in graph.output:
        elem_type, dims = _type_of(value)
        if elem_type != onnx.TensorProto.FLOAT or len(dims) != 2 or dims[1] != _WIDTHS[value.name]:
            raise ValueError(f"{path}: the ONNX graph's output {value.name} is "
                             f"{onnx.TensorProto.DataType.Name(elem_type)} {dims}, not FLOAT [batch, "
                             f"{_WIDTHS[value.name]}]")
    return graph


def _type_of(value: onnx.ValueInfoProto) -> tuple[int, list[int | str]]:
    """A graph input's or output's element type and dims, each dim a number or a symbolic name."""
    tensor = value.type.tensor_type
    return tensor.elem_type, [dim.dim_value if dim.HasField("dim_value") else dim.dim_param for dim in tensor.shape.dim]
