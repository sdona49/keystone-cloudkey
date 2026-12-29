"""YOLOX Focus (4 strided slices + concat) -> equivalent 2x2 stride-2 conv, which every runtime accelerates."""
import sys, numpy as np, onnx
from onnx import helper as h, numpy_helper as nh
m = onnx.load(sys.argv[1]); g = m.graph; inp = g.input[0].name
prod = {o: n for n in g.node for o in n.output}
def root(x):
    off = [0, 0]
    while x != inp:
        n = prod[x]; assert n.op_type == "Slice", n.op_type
        c = [nh.to_array(next(i for i in g.initializer if i.name == k)) if any(i.name == k for i in g.initializer) else nh.to_array(prod[k].attribute[0].t) for k in n.input[1:]]
        for s, a in zip(c[0], c[2]): off[int(a) - 2] += int(s)
        x = n.input[0]
    return off
cat = next(n for n in g.node if n.op_type == "Concat" and all(prod.get(i) is not None and prod[i].op_type == "Slice" for i in n.input) and len(n.input) == 4)
w = np.zeros((12, 3, 2, 2), np.float32)
for k, i in enumerate(cat.input):
    y, x = root(i)
    for c in range(3): w[k * 3 + c, c, y, x] = 1
g.initializer.append(nh.from_array(w, "focus_w"))
g.node.insert(list(g.node).index(cat), h.make_node("Conv", [inp, "focus_w"], [cat.output[0]], kernel_shape=[2, 2], strides=[2, 2], name="focus_conv")); g.node.remove(cat)
while True:
    used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    dead = [n for n in g.node if not any(o in used for o in n.output)]
    if not dead: break
    for n in dead: g.node.remove(n)
if len(sys.argv) > 3:
    d = g.input[0].type.tensor_type.shape.dim; d[0].dim_value = 1; d[2].dim_value = d[3].dim_value = int(sys.argv[3])
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
