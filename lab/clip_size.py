"""MobileCLIP2 vision model at another picture size, written so that pnnx makes plain ncnn layers of it: clip_size.py IN.onnx OUT.onnx SIZE"""
import sys, numpy as np, onnx
from onnx import helper, numpy_helper as H
src, dst, size = sys.argv[1], sys.argv[2], int(sys.argv[3]); m = onnx.load(src); g = m.graph
C = {t.name: H.to_array(t) for t in g.initializer}
for n in g.node:
    if n.op_type == "Constant" and n.attribute[0].name == "value": C[n.output[0]] = H.to_array(n.attribute[0].t)
user = {}
for n in g.node:
    for i in n.input: user.setdefault(i, []).append(n)
def const(v):
    name = "sz_%d" % len(g.initializer); g.initializer.append(H.from_array(np.array(v, "i8"), name)); return name
def grid(t): k = round(t ** .5) * size; assert k % 256 == 0, "size does not fit"; return k // 256
drop, new = set(), []
for n in g.node:
    if n.op_type == "Reshape" and n.input[1] in C and C[n.input[1]].size > 2:
        s = C[n.input[1]].tolist(); s[0] = 1
        if len(s) == 3: s = [grid(x) ** 2 if x in (16, 64, 256) else x for x in s]
        elif len(s) == 4: s[2:] = [grid(s[2] ** 2)] * 2
        elif len(s) == 5:
            t, _, h, w = grid(s[1]) ** 2, *s[2:]; tr = user[n.output[0]][0]; assert tr.op_type == "Transpose"
            parts = [n.output[0] + "_%d" % i for i in range(3)]; new.append(helper.make_node("Split", [n.input[0], const([h * w] * 3)], parts, axis=2)); drop |= {id(n), id(tr)}
            for sl in user[tr.output[0]]:
                i = int(C[sl.input[1]][0]); sq = user[sl.output[0]][0]; assert sl.op_type == "Slice" and sq.op_type == "Squeeze"; drop |= {id(sl), id(sq)}
                new += [helper.make_node("Reshape", [parts[i], const([1, t, h, w])], [parts[i] + "r"]), helper.make_node("Transpose", [parts[i] + "r"], [sq.output[0]], perm=[0, 2, 1, 3])]
            continue
        n.input[1] = const(s)
    if id(n) not in drop: new.append(n)
new = [n for n in new if id(n) not in drop]
del g.node[:]; g.node.extend(new)
d = g.input[0].type.tensor_type.shape.dim; d[0].dim_value = 1; d[2].dim_value = d[3].dim_value = size
del g.value_info[:]; onnx.save(m, dst)
