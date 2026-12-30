"""Repack the speech model for a slow 32-bit ARM CPU: speech_recipe.py MODEL.int8.onnx OUTDIR

The original has 8-bit convolutions, which are several times slower here than ordinary ones. This turns those back into
float32, keeps the matrices at 8 bits, and lets onnxruntime fuse what it can, so that loading takes less time.
Writes speech.json, which tells deploy/rebuild.py how to make the new file from the original, and model.onnx to compare with.
"""
import collections,hashlib,json,os,sys,numpy as np,onnx,onnxruntime as ort
from onnx import numpy_helper as nh
src,out=sys.argv[1:3]; raw=open(src,"rb").read(); m=onnx.load_from_string(raw); g=m.graph
init={t.name:t for t in g.initializer}; use=collections.defaultdict(list); made={}
for n in g.node:
    for i in n.input: use[i].append(n)
    for o in n.output: made[o]=n
where={}; cur=0; ops_for={}   # new weight -> how to make it
def place(t):
    if t.name not in where:
        where[t.name]=raw.find(t.raw_data); assert where[t.name]>0 and raw.find(t.raw_data,where[t.name]+1)<0,t.name
    return where[t.name]
drop=[]
for n in list(g.node):
    if n.op_type=="ConvInteger":
        cast,=use[n.output[0]]; mul,=use[cast.output[0]]; dql=made[n.input[0]]; scales=made[next(i for i in mul.input if i!=cast.output[0])]
        w,zero=init[n.input[1]],int(nh.to_array(init[n.input[3]])); scale=nh.to_array(init[next(i for i in scales.input if i in init)]).reshape(()); assert dql.op_type=="DynamicQuantizeLinear" and scales.op_type=="Mul"
        x=((nh.to_array(w).astype("f8")-zero)*float(scale)).astype("<f4"); name=w.name+"_float"
        ops_for[hashlib.sha1(x.tobytes()).digest()]=["u8f",place(w),x.size,zero,float(scale)]
        new=onnx.helper.make_node("Conv",[dql.input[0],name],[mul.output[0]],name=n.name); new.attribute.extend(n.attribute)
        g.initializer.append(nh.from_array(x,name)); g.node.insert(list(g.node).index(mul),new)
        for d in (n,cast,mul,scales): g.node.remove(d)
        if all(all(u in drop or u not in g.node for u in use[o]) for o in dql.output): g.node.remove(dql)
    elif n.op_type=="MatMulInteger":
        w,z=init[n.input[1]],init[n.input[3]]
        if w.data_type==onnx.TensorProto.UINT8:
            at=place(w); a=(nh.to_array(w)^0x80).view("i1"); zero=(nh.to_array(z)^0x80).view("i1")
            ops_for[hashlib.sha1(a.tobytes()).digest()]=["x80",at,a.size]; w.CopyFrom(nh.from_array(a,w.name)); z.CopyFrom(nh.from_array(zero,z.name))
keep={i for n in g.node for i in n.input}|{o.name for o in g.output}
for t in list(g.initializer):
    if t.name not in keep: g.initializer.remove(t)
os.makedirs(out,exist_ok=True); tmp=out+"/plain.onnx"; onnx.save(m,tmp); print(collections.Counter(n.op_type for n in g.node).most_common(8))
o=ort.SessionOptions(); o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED; o.optimized_model_filepath=out+"/fused.onnx"
ort.InferenceSession(tmp,o,providers=["CPUExecutionProvider"]); f=onnx.load(out+"/fused.onnx"); print("fused",collections.Counter(n.op_type for n in f.graph.node).most_common(12),[(p.domain,p.version) for p in f.opset_import])
for p in list(f.opset_import):   # onnxruntime lists every domain that it knows
    if p.domain not in {n.domain for n in f.graph.node}|{""}: f.opset_import.remove(p)
del f.graph.value_info[:]
data=f.SerializeToString(); ops=[]; at=0; same=0
for t in f.graph.initializer:
    b=t.raw_data
    if len(b)<256: continue
    how=ops_for.get(hashlib.sha1(b).digest())
    if how is None:
        i=raw.find(b); how=["c",i,len(b)] if i>0 else None
    if how is None: print("literal",t.name,t.data_type,list(t.dims),len(b)); continue
    i=data.index(b,at); ops+=[data[at:i].hex(),how]; at=i+len(b)
ops.append(data[at:].hex()); open(out+"/model.onnx","wb").write(data)
json.dump({"source_sha256":hashlib.sha256(raw).hexdigest(),"sha256":hashlib.sha256(data).hexdigest(),"ops":ops},open(out+"/speech.json","w"),separators=(",",":"))
print(len(data),"bytes,",os.path.getsize(out+"/speech.json"),"in the recipe,",len(ops),"steps"); os.remove(tmp); os.remove(out+"/fused.onnx")
