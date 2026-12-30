"""Time an ncnn model on the Cloud Key: nc.py NAME SIZE [HEIGHT] [runs] with NAME.ncnn.param and NAME.ncnn.bin"""
import ctypes as C, resource, sys, time, re
import numpy as np
open("/proc/self/oom_score_adj", "w").write("1000")
n = C.CDLL("/opt/libncnn.so"); P = C.c_void_p
def f(name, r, *a): g = getattr(n, "ncnn_" + name); g.restype, g.argtypes = r, a; return g
net = f("net_create", P)(); o = f("option_create", P)(); f("option_set_num_threads", None, P, C.c_int)(o, 4); f("net_set_option", None, P, P)(net, o)
lp, lm = f("net_load_param", C.c_int, P, C.c_char_p), f("net_load_model", C.c_int, P, C.c_char_p)
m, w = sys.argv[1], int(sys.argv[2]); h = int(sys.argv[3]) if len(sys.argv) > 3 else w; runs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
t = time.time(); assert lp(net, (m + ".ncnn.param").encode()) == 0 and lm(net, (m + ".ncnn.bin").encode()) == 0; load = time.time() - t
x = np.random.default_rng(0).random((3, h, w), "f4"); step = (w * h * 4 + 15) // 16 * 4
buf = np.zeros((3, step), "f4"); buf[:, :w * h] = x.reshape(3, -1)
mk, inp, ext = f("mat_create_external_3d", P, C.c_int, C.c_int, C.c_int, P, P), f("extractor_input", C.c_int, P, C.c_char_p, P), f("extractor_extract", C.c_int, P, C.c_char_p, C.POINTER(P))
ec, ed, md = f("extractor_create", P, P), f("extractor_destroy", None, P), f("mat_destroy", None, P)
outs = sorted(set(re.findall(r"\bout\d+\b", open(m + ".ncnn.param").read()))); ts = []
for _ in range(runs):
    t = time.time(); mat = mk(w, h, 3, buf.ctypes.data, None); e = ec(net); assert inp(e, b"in0", mat) == 0
    for name in outs: r = P(); assert ext(e, name.encode(), C.byref(r)) == 0, name; md(r)
    ed(e); md(mat); ts.append(time.time() - t)
print("%s %dx%d: %.2f s (load %.1f), peak %d MB" % (m.rsplit("/", 1)[-1], w, h, sorted(ts)[len(ts) // 2], load, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), flush=True)
