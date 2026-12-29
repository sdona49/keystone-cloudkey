"""Shrink the graphs from git_export.py to 8 bits: git_recipe.py CHECKPOINT WORKDIR OUTDIR

Writes look224.onnx and say.onnx without weights, and git.json, which tells deploy/rebuild.py how to make their shared
weight file git.bin from the original checkpoint. Also writes git.bin, to compare with.
"""
import hashlib,json,struct,sys,zipfile,numpy as np,onnx,torch
from onnx import numpy_helper as nh, TensorProto
from onnxruntime.quantization import quantize_dynamic,QuantType
ck,work,out=sys.argv[1:4]
raw=open(ck,"rb").read(); by={}
for i in zipfile.ZipFile(ck).infolist():
    if "/data/" not in i.filename: continue
    assert i.compress_type==0
    n,e=struct.unpack("<HH",raw[i.header_offset+26:i.header_offset+30]); by.setdefault(i.file_size,[]).append(i.header_offset+30+n+e)
H={}
for k,v in torch.load(ck,map_location="cpu",weights_only=True).items():
    a=v.numpy()
    if a.dtype!=np.float32: continue
    b=a.tobytes(); o=next(o for o in by[len(b)] if raw[o:o+len(b)]==b)
    H[hashlib.sha1(b).digest()]=("c",o,a.shape)
    H[hashlib.sha1(a.astype("<f2").tobytes()).digest()]=("h",o,a.shape)
    if a.ndim==2: H[hashlib.sha1(a.T.tobytes()).digest()]=("t",o,a.shape)
def q8(o,rows,cols):   # one scale per output, which is a row of the PyTorch matrix
    w=np.frombuffer(raw,"<f4",rows*cols,o).reshape(rows,cols).astype("f8")
    s=(np.abs(w).max(1)/127).astype("<f4"); return s,np.rint(w/s[:,None].astype("f8")).clip(-127,127).astype("i1").T
blob=bytearray(); ops=[]; seen={}
def put(key,data):
    if key not in seen:
        pad=-len(blob)%64
        if pad: ops.append("00"*pad); blob.extend(b"\0"*pad)
        seen[key]=(len(blob),len(data)); ops.append(list(key)); blob.extend(data)
    return seen[key]
def ext(t,place,dtype,dims):
    x=TensorProto(); x.name=t.name; x.data_type=dtype; x.dims.extend(dims); x.data_location=TensorProto.EXTERNAL
    for k,v in (("location","git.bin"),("offset",str(place[0])),("length",str(place[1]))): e=x.external_data.add(); e.key=k; e.value=v
    t.CopyFrom(x)
for g in ("look224","say"):
    where={}
    for t in onnx.load(f"{work}/{g}.onnx").graph.initializer:
        h=H.get(hashlib.sha1(nh.to_array(t).tobytes()).digest())
        if h: where[t.name]=h
    quantize_dynamic(f"{work}/{g}.onnx",f"{work}/{g}.q.onnx",weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=["MatMul"])
    m=onnx.load(f"{work}/{g}.q.onnx"); left=0
    for t in m.graph.initializer:
        n=t.name; base=next((n[:-len(s)] for s in ("_quantized","_scale") if n.endswith(s)),None)
        if base in where:
            kind,o,(r,c)=where[base]; assert kind=="t",(n,kind); s,q=q8(o,r,c)
            if n.endswith("_scale"):
                assert list(t.dims)==[r],t.dims; assert np.allclose(nh.to_array(t),s,rtol=2e-2),n; ext(t,put(("s8",o,r,c),s.tobytes()),TensorProto.FLOAT,[r])
            else: assert list(t.dims)==[c,r]; ext(t,put(("q8",o,r,c),q.tobytes()),TensorProto.INT8,[c,r])
        elif n in where and len(t.raw_data)>256:
            kind,o,sh=where[n]; b=nh.to_array(t).tobytes(); ext(t,put(("c",o,len(b)) if kind=="c" else ("h",o,len(b)*2) if kind=="h" else ("t",o,*sh),b),t.data_type,list(t.dims))
        else: left+=len(t.SerializeToString())
    onnx.save(m,f"{out}/{g}.onnx"); print(g,"literal bytes",left,"nodes",len(m.graph.node))
open(f"{out}/git.bin","wb").write(blob)
json.dump({"source_sha256":hashlib.sha256(raw).hexdigest(),"sha256":hashlib.sha256(blob).hexdigest(),"ops":ops},open(f"{out}/git.json","w"),separators=(",",":"))
print(len(blob),len(ops))
