"""Evaluate declared global resident definitions with torch on the execution device."""
from collections.abc import Mapping
import math

import torch

from autokernel.kernel.expr import Cast, Binary, Concat, Const, Mask, Reduce, Restrict, Tensor, Unary, mul_factors


TORCH_DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, "int32": torch.int32, "int64": torch.int64}


def evaluate(g, root, values, output_axes, device="cuda"):
    """Evaluate a resident definition from operands in their declared storage precision."""
    def read(name):
        value = values[name]
        return value.to(device=device, dtype=TORCH_DT.get(g.tensors[name].dtype, value.dtype))

    return _evaluate(g, root, read, output_axes, device)


def _evaluate(g, root, read, output_axes, device="cuda"):
    """Evaluate named axes in torch, using einsum for contractions and the caller's operand values."""
    from autokernel.runtime.lib import _split
    cache, tensors = {}, {}

    def align(value, axes, order):
        present = [a for a in order if a in axes]
        value = value.permute([axes.index(a) for a in present])
        shape = dict(zip(present, value.shape))
        return value.reshape([shape.get(a, 1) for a in order])

    def rec(node):
        if node.id in cache:
            return cache[node.id]
        if isinstance(node, Tensor):
            if node.name not in tensors:
                value = read(node.name).to(device)
                if value.is_floating_point():
                    value = value.float()
                # leaf sizes from the value itself: a library leaf evaluates a unit's tile, smaller than declared
                tensors[node.name] = _split(g, node.name, value)
            value, axes = tensors[node.name], node.axes
        elif isinstance(node, Const):
            value, axes = torch.tensor(node.value, dtype=torch.float32, device=device), ()
        elif isinstance(node, Reduce):
            if node.op == "sum":
                bound, operand = [], node
                while isinstance(operand, Reduce) and operand.op == "sum" and operand.axis not in bound:
                    bound.append(operand.axis)
                    operand = operand.x
                factors = [rec(f) for f in mul_factors(operand)]
                labels = list(dict.fromkeys(a for _, ax in factors for a in ax))
                axes = tuple(a for a in labels if a not in bound)
                arguments = []
                for value, ax in factors:
                    arguments.extend((value, [labels.index(a) for a in ax]))
                value = torch.einsum(*arguments, [labels.index(a) for a in axes])
                missing = math.prod(g.axes[a].size for a in bound if a not in labels)
                if missing != 1:
                    value = value * missing
            else:
                value, axes = rec(node.x)
                if node.axis in axes:
                    value = value.amax(dim=axes.index(node.axis))
                    axes = tuple(a for a in axes if a != node.axis)
        elif isinstance(node, Binary):
            a, aa = rec(node.a)
            b, ba = rec(node.b)
            axes = tuple(dict.fromkeys((*aa, *ba)))
            a, b = align(a, aa, axes), align(b, ba, axes)
            value = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div, "eq": torch.eq}[node.op](a, b)
            if node.op == "eq":
                value = value.float()
        elif isinstance(node, Cast):
            value, axes = rec(node.x)
            value = value.to(TORCH_DT[node.dst_dtype]).float()
        elif isinstance(node, Unary):
            value, axes = rec(node.x)
            fn = {"inv": torch.reciprocal, "neg": torch.neg, "silu": torch.nn.functional.silu}.get(node.fn)
            value = (fn or getattr(torch, node.fn))(value)
        elif isinstance(node, Concat):
            pieces = []
            for part, child in node.parts:
                value, ax = rec(child)
                ax = tuple(node.axis if a == part else a for a in ax)
                pieces.append((value, ax))
            # (a point component's value lacks the axis: aligned, it is one index of it)
            axes = tuple(dict.fromkeys((*(a for _, ax in pieces for a in ax), node.axis)))
            pieces = [align(value, ax, axes) for value, ax in pieces]
            shape = [max(value.shape[i] for value in pieces) for i in range(len(axes))]
            pieces = [value.expand([value.shape[i] if axes[i] == node.axis else size for i, size in enumerate(shape)])
                      for value in pieces]
            value = torch.cat(pieces, dim=axes.index(node.axis))
        elif isinstance(node, Restrict):
            value, axes = rec(node.x)
            if node.part is None:                  # (a point read: index offset, the axis dropped)
                value = value.select(axes.index(node.axis), node.offset)
                axes = tuple(a for a in axes if a != node.axis)
            else:
                value = value.narrow(axes.index(node.axis), node.offset, g.axes[node.part].size)
                axes = tuple(node.part if a == node.axis else a for a in axes)
        elif isinstance(node, Mask):
            value, ax = rec(node.x)
            axes = tuple(dict.fromkeys((*ax, node.row_axis, node.col_axis)))
            value = align(value, ax, axes)

            def positions(axis, mapping):
                index = torch.arange(g.axes[axis].size, device=device)
                if mapping[0] == "block":
                    index = index + mapping[1]
                else:
                    chunk, world, rank = mapping[1:]
                    index = torch.where(index < chunk, rank * chunk + index,
                                        (2 * world - 1 - rank) * chunk + index - chunk)
                shape = [1] * len(axes)
                shape[axes.index(axis)] = index.numel()
                return index.reshape(shape)

            row, col = positions(node.row_axis, node.row_map), positions(node.col_axis, node.col_map)
            valid = row >= col
            if node.window is not None:
                valid &= row - col < node.window
            value = torch.where(valid, value, -torch.inf)
        else:
            raise TypeError(node)
        cache[node.id] = value, tuple(axes)
        return cache[node.id]

    value, axes = rec(root)
    if set(axes) != set(output_axes):
        raise ValueError(f"expression axes {axes} differ from its storage axes {output_axes}")
    return align(value, axes, output_axes)


class DefinedValues(Mapping):
    """Resolve derived residents from the same primary values used by the reference, without retaining GPU scratch."""

    def __init__(self, g, values, device):
        self.g, self.values, self.device = g, values, device
        self.active = set()

    def __getitem__(self, name):
        if name not in self.g.definitions:
            return self.values[name]
        if name in self.active:
            raise ValueError(f"cyclic resident definition for {name}")
        if not self.active:
            from autokernel.mesh.egraph import is_static

            if not is_static(self.g, self.g.definitions[name]):
                raise ValueError(f"{name}: resident definition requires acyclic inputs that stay static during the step")
        self.active.add(name)
        try:
            axes = tuple(p for a in self.g.tensors[name].axes for p in self.g.leaf_axes(a))
            value = evaluate(self.g, self.g.definitions[name], self, axes, self.device)
            return value.reshape(tuple(self.g.axes[a].size for a in self.g.tensors[name].axes))
        finally:
            self.active.remove(name)

    def __iter__(self):
        return iter(dict.fromkeys((*self.values.keys(), *self.g.definitions)))

    def __len__(self):
        return len(set(self.values.keys()) | self.g.definitions.keys())
