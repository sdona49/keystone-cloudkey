import sys,time; sys.path[:0]=['r/fastmath','.']
import numpy as np, onnxruntime as ort
from asr import load,N,dist,level
from nemo import *
def S(f,t=4):
    o=ort.SessionOptions(); o.intra_op_num_threads=t; o.log_severity_level=3; o.register_custom_ops_library('./q86.so'); return ort.InferenceSession(f,o)
def model(spec):
    kind,enc=spec.split('=')
    d=enc.rsplit('/',1)[0]+'/'; v=tokens(d+'tokens.txt')
    if kind=='ctc': return Ctc(S(enc),v)
    return Transducer(S(enc),S(d+'decoder.int8.onnx' if kind=='tdt6' else d+'decoder.onnx'),S(d+'joiner.int8.onnx' if kind=='tdt6' else d+'joiner.onnx'),v,128 if kind=='tdt6' else 80)
if __name__=='__main__':
    n=int(sys.argv[1]); sets={"far":load("data/sdm.parquet",n),"read":load("data/other.parquet",n//2)}
    for k in sys.argv[2:]:
        m=model(k); r=[]
        for a,s in sets.items():
            e=w=0;t=time.time();d=0
            for x,ref in s: h=N(m(level(x))).split(); q=N(ref).split(); e+=dist(q,h); w+=len(q); d+=len(x)/16000
            r.append(f"{a}: {100*e/w:.1f}% {(time.time()-t)/d*60:.1f}s/min")
        print(k,*r,flush=True)
