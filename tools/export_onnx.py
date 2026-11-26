"""Export one trained PlantSEResNet (SPATIAL/LONG3 family) to ONNX for in-browser inference.

The graph takes N views of a 320x320 RGB image in [0,1] (NCHW float32), applies the same
per-image standardization as training (team.standardize), and returns class logits and
rotation-head logits. TTA "orient" (8 dihedral views weighted by the rotation posterior) is
done in the browser, mirroring dq_final.tta().

Usage: python export_onnx.py CHECKPOINT OUT.onnx [--fp32]
"""
import argparse, sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

ENGINE_DIR = Path("/data/ubuntu-data/Documents/project/Lomba/dateraquest/kaggle_jobs/campaign_v8")
sys.path.insert(0, str(ENGINE_DIR))
import team_v4_components as team  # noqa: E402
import train_v4_spatial_kaggle as engine  # noqa: E402


def build(checkpoint):
    config = engine.Config(variant="SPATIAL3")
    model = engine.make_model(config, 0)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    model.load_state_dict(state, strict=True)
    return model.eval()


def fold_batchnorm(module):
    """Fold every Conv2d -> BatchNorm2d pair inside nn.Sequential containers (eval mode)."""
    for child in module.children():
        fold_batchnorm(child)
    if isinstance(module, nn.Sequential):
        layers = list(module)
        for i in range(len(layers) - 1):
            if isinstance(layers[i], nn.Conv2d) and isinstance(layers[i + 1], nn.BatchNorm2d):
                module[i] = fuse_conv_bn_eval(layers[i], layers[i + 1])
                module[i + 1] = nn.Identity()
    return module


class Exported(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        x = team.standardize(x)
        logits, rot, _ = self.net(x, aux=True)
        return logits, rot


def quantize_weights(model_proto):
    """Weight-only int8 (per output channel): initializer -> DequantizeLinear -> consumer.
    Compute stays float32; only storage shrinks (~4x)."""
    import onnx
    from onnx import helper, numpy_helper
    graph = model_proto.graph
    inits = {t.name: t for t in graph.initializer}
    consumers = {}
    for node in graph.node:
        for idx, name in enumerate(node.input):
            consumers.setdefault(name, []).append((node, idx))
    new_inits, new_nodes, done = [], [], 0
    for name, tensor in list(inits.items()):
        uses = consumers.get(name, [])
        if not uses:
            continue
        w = numpy_helper.to_array(tensor)
        if w.dtype != np.float32 or w.ndim not in (2, 4) or w.size < 1024:
            continue
        ok = all((n.op_type == "Conv" and i == 1) or (n.op_type == "Gemm" and i == 1) for n, i in uses)
        if not ok:
            continue
        gemm_transposed = any(n.op_type == "Gemm" for n, _ in uses) and not any(
            a.name == "transB" and a.i == 1 for n, _ in uses if n.op_type == "Gemm" for a in n.attribute)
        axis = 1 if gemm_transposed else 0
        moved = np.moveaxis(w, axis, 0).reshape(w.shape[axis], -1)
        scale = np.abs(moved).max(1) / 127.0
        scale[scale == 0] = 1.0
        shape = [1] * w.ndim
        shape[axis] = -1
        q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
        qname, sname, zname, dname = name + "_q", name + "_scale", name + "_zero", name + "_dq"
        new_inits += [numpy_helper.from_array(q, qname),
                      numpy_helper.from_array(scale.astype(np.float32), sname),
                      numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), zname)]
        new_nodes.append(helper.make_node("DequantizeLinear", [qname, sname, zname], [dname], axis=axis, name=dname))
        for node, idx in uses:
            node.input[idx] = dname
        graph.initializer.remove(tensor)
        done += 1
    graph.initializer.extend(new_inits)
    for node in reversed(new_nodes):
        graph.node.insert(0, node)
    onnx.checker.check_model(model_proto)
    return model_proto, done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--fp32", action="store_true", help="skip int8 weight storage")
    args = parser.parse_args()
    import onnx

    net = fold_batchnorm(build(args.checkpoint))
    wrapped = Exported(net).eval()
    dummy = torch.rand(8, 3, 320, 320)
    tmp = Path(args.out).with_suffix(".fp32.onnx")
    torch.onnx.export(wrapped, (dummy,), str(tmp), input_names=["image"], output_names=["logits", "rot"],
                      dynamic_axes={"image": {0: "views"}, "logits": {0: "views"}, "rot": {0: "views"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    proto = onnx.load(str(tmp))
    if args.fp32:
        tmp.rename(args.out)
        print("saved fp32", args.out)
        return
    proto, count = quantize_weights(proto)
    onnx.save(proto, args.out)
    tmp.unlink()
    print(f"saved int8-weight model {args.out}; quantized tensors: {count}")


if __name__ == "__main__":
    main()
