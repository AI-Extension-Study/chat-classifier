"""v3's export: a network to ONNX at opset OPSET, B and C's weights to 8 bits, and a candidate's model file in
data/models/.

to_onnx uses torch.onnx.export's torch.export-based exporter, with model_file.INPUTS as int64 [batch, seq], both axes
dynamic, and model_file.OUTPUTS. torch 2.15's exporter writes opset 18 and converts the graph down to the opset asked
for. That conversion can fail, and the exporter then logs it and keeps opset 18 (it does for ReduceL2, see nets._EPS),
so to_onnx refuses a graph that is not at OPSET or that onnx's checker refuses.

quantize is onnxruntime's dynamic quantization with int8 weights. Every MatMul with a constant weight becomes a
MatMulInteger (onnxruntime rewrites each Gemm, the heads, as a MatMul first), and every float table a Gather reads
(the word, position and token type embeddings) is stored as int8 and dequantized after the Gather. By default
onnxruntime stores a Gather's table in its activation type, uint8 with a zero point; TensorQuantOverrides sets those
tables to int8. The activations are quantized when the graph runs, per tensor, so a B or C file labels one message
per run (model_file.ModelFile.predict). Candidate A skips quantize, which refuses its graph: its 8-bit module exports
int8 rows already (nets.StaticNet.quantized), and its two heads stay float32.
"""

import copy
import tempfile
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from chatcls import store
from chatcls.v3 import model_file
from chatcls.v3.model_file import INPUTS, OUTPUTS

OPSET = 17
_WEIGHT_OPS = ("MatMul", "Gemm", "Gather")
_EIGHT_BIT = (onnx.TensorProto.INT8, onnx.TensorProto.UINT8)


def _example() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two inputs of 8 ids, the second padded, for the exporter to trace. Not 1 and not 0 long on either axis, since
    torch.export fixes an axis whose example size is 0 or 1. Every id is 0, a row of any vocabulary."""
    input_ids = torch.zeros((2, 8), dtype=torch.int64)
    attention_mask = torch.tensor([[1] * 8, [1] * 5 + [0] * 3])
    token_type_ids = torch.tensor([[0] * 4 + [1] * 4, [0] * 3 + [1] * 2 + [0] * 3])
    return input_ids, attention_mask, token_type_ids


def _dynamic_shapes() -> dict:
    """Both axes of every input dynamic, named batch and seq in the graph. The other two inputs share input_ids'
    axes; naming them again makes the exporter warn that a name repeats, so they are left to it as DYNAMIC."""
    batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq")
    shared = {0: torch.export.Dim.DYNAMIC, 1: torch.export.Dim.DYNAMIC}
    return {"input_ids": {0: batch, 1: seq}, "attention_mask": shared, "token_type_ids": dict(shared)}


def _opset(model: onnx.ModelProto) -> int | None:
    return {entry.domain: entry.version for entry in model.opset_import}.get("")


def to_onnx(net: nn.Module) -> bytes:
    """net's ONNX graph at opset OPSET, as bytes. net's forward takes input_ids, attention_mask and token_type_ids and
    returns the main and commercial logits. A copy of net on the CPU in eval mode (dropout off) is exported, so net
    keeps its device and mode. Raises ValueError for a graph that is not at OPSET or that onnx's checker refuses."""
    exported = copy.deepcopy(net).cpu().eval()
    program = torch.onnx.export(exported, _example(), input_names=list(INPUTS), output_names=list(OUTPUTS),
                                opset_version=OPSET, dynamic_shapes=_dynamic_shapes(), dynamo=True, verbose=False)
    model = program.model_proto
    written = _opset(model)
    if written != OPSET:
        raise ValueError(f"the exporter wrote opset {written}, not {OPSET}: torch {torch.__version__} writes opset 18 "
                         "and converts down, and the conversion failed for an op of this net (ReduceL2 is one)")
    try:
        onnx.checker.check_model(model, full_check=True)
    except (onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as error:
        raise ValueError(f"onnx's checker refuses the exported graph: {error}") from error
    return model.SerializeToString()


def _float_inputs(model: onnx.ModelProto, op_types: tuple[str, ...]) -> list[str]:
    """The float32 initializers that a node of op_types reads."""
    floats = {init.name for init in model.graph.initializer if init.data_type == onnx.TensorProto.FLOAT}
    return sorted({name for node in model.graph.node if node.op_type in op_types
                   for name in node.input if name in floats})


def quantize(onnx_bytes: bytes) -> bytes:
    """onnx_bytes, a float graph from to_onnx (B's or C's), with int8 weights, by onnxruntime's dynamic quantization
    (see the module's docstring).

    Raises ValueError for a graph that already holds 8-bit initializers, and if a float weight is left: a MatMul,
    Gemm or Gather that onnxruntime did not quantize. A's graph is refused: its per-row float32 scales are a table a
    Gather reads, which this would store as one 8-bit table with a single scale, and nothing would fail.
    """
    model = onnx.load_model_from_string(onnx_bytes)
    held = sorted(init.name for init in model.graph.initializer if init.data_type in _EIGHT_BIT)
    if held:
        raise ValueError(f"the graph already holds 8-bit initializers ({', '.join(held)}): quantize takes a float "
                         "graph from to_onnx, and A's 8-bit module is written as it is")
    overrides = {table: [{"quant_type": QuantType.QInt8}] for table in _float_inputs(model, ("Gather",))}
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "quantized.onnx"
        quantize_dynamic(model, out, weight_type=QuantType.QInt8, extra_options={"TensorQuantOverrides": overrides})
        data = out.read_bytes()
    left = _float_inputs(onnx.load_model_from_string(data), _WEIGHT_OPS)
    if left:
        raise ValueError(f"onnxruntime left float weights: {', '.join(left)}")
    return data


def write_candidate(version: int, candidate: str, onnx_bytes: bytes, *, base: str, base_revision: str,
                    tokenizer_json: str) -> Path:
    """model_file.write_model to data/models/v<version>-candidate-<candidate>.bin, and that path.

    A model changes only with its version. Once evaluation has recorded a version in reports/v<N>/metrics.json, which
    git keeps (store.recorded_sha256), its candidates are fixed: none is written again, not even with the same bytes,
    and a retrained one is the next version. Nor is a candidate's file overwritten with other bytes; the same bytes
    again are fine. write_model refuses a file over MAX_BYTES and a graph whose inputs or outputs are not the header's.
    Each refusal raises ValueError and changes no file in data/models/, though the folder itself may have been made
    (store._replacing makes it first).
    """
    model_file._check_identity(version, candidate, base, base_revision)
    recorded = store.recorded_sha256(version)
    if recorded is not None:
        raise ValueError(f"version {version} is recorded in {store.reports_dir() / f'v{version}'} with model sha256 "
                         f"{recorded}, so its candidates are fixed: train version {version + 1}")
    path = store.data_dir() / "models" / f"v{version}-candidate-{candidate}.bin"
    with store._replacing(path) as tmp:
        model_file.write_model(tmp, version=version, candidate=candidate, base=base, base_revision=base_revision,
                               tokenizer_json=tokenizer_json, onnx_bytes=onnx_bytes)
        data = tmp.read_bytes()
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"{path} holds candidate {candidate} of version {version} with other bytes, and a model "
                             f"changes only with its version: train version {version + 1}, or delete {path.name} if "
                             f"version {version} was never used")
    return path
