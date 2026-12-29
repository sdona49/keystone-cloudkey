"""Export microsoft/git-base-coco (MIT) as two ONNX graphs: git_export.py CHECKPOINT PICTURE_SIZE OUTDIR

look: the picture -> what the sentence writer remembers of it (keys and values for its six layers), run once
say:  the words so far -> the next word, run once per word
"""
import json,struct,sys,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
torch.set_grad_enabled(False)
SD={k:v.float() for k,v in torch.load(sys.argv[1],map_location="cpu",weights_only=True).items()}
class VL(nn.Module):
    def __init__(s,p):
        super().__init__(); s.n1=nn.LayerNorm(768); s.n2=nn.LayerNorm(768)
        s.q,s.k,s.v,s.o=[nn.Linear(768,768) for _ in range(4)]; s.f1=nn.Linear(768,3072); s.f2=nn.Linear(3072,768)
        for m,n in ((s.n1,"layer_norm1"),(s.n2,"layer_norm2"),(s.q,"self_attn.q_proj"),(s.k,"self_attn.k_proj"),(s.v,"self_attn.v_proj"),(s.o,"self_attn.out_proj"),(s.f1,"mlp.fc1"),(s.f2,"mlp.fc2")):
            m.weight.data=SD[f"{p}.{n}.weight"]; m.bias.data=SD[f"{p}.{n}.bias"]
    def forward(s,x):
        y=s.n1(x); h=lambda t:t.reshape(1,-1,12,64).transpose(1,2)
        a=F.scaled_dot_product_attention(h(s.q(y)),h(s.k(y)),h(s.v(y))); x=x+s.o(a.transpose(1,2).reshape(1,-1,768))
        y=s.f1(s.n2(x)); return x+s.f2(y*torch.sigmoid(QG*y))
QG=1.702
class TL(nn.Module):
    def __init__(s,p):
        super().__init__(); s.q,s.k,s.v,s.o=[nn.Linear(768,768) for _ in range(4)]; s.f1=nn.Linear(768,3072); s.f2=nn.Linear(3072,768)
        s.n1=nn.LayerNorm(768,eps=1e-12); s.n2=nn.LayerNorm(768,eps=1e-12)
        for m,n in ((s.q,"attention.self.query"),(s.k,"attention.self.key"),(s.v,"attention.self.value"),(s.o,"attention.output.dense"),(s.n1,"attention.output.LayerNorm"),(s.f1,"intermediate.dense"),(s.f2,"output.dense"),(s.n2,"output.LayerNorm")):
            m.weight.data=SD[f"{p}.{n}.weight"]; m.bias.data=SD[f"{p}.{n}.bias"]
    def forward(s,x,pk=None,pv=None):
        h=lambda t:t.reshape(1,-1,12,64).transpose(1,2); q,k,v=h(s.q(x)),h(s.k(x)),h(s.v(x))
        if pk is not None: k=torch.cat([pk,k],2); v=torch.cat([pv,v],2)
        a=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(1,-1,768); x=s.n1(x+s.o(a))
        return s.n2(x+s.f2(F.gelu(s.f1(x)))),k,v
V="git.image_encoder.vision_model"
class Look(nn.Module):
    def __init__(s,size=224):
        super().__init__(); s.c=nn.Conv2d(3,768,16,16,bias=False); s.c.weight.data=SD[f"{V}.embeddings.patch_embedding.weight"]
        pos=SD[f"{V}.embeddings.position_embedding.weight"]; g=size//16
        if g!=14: pos=torch.cat([pos[:1],F.interpolate(pos[1:].reshape(1,14,14,768).permute(0,3,1,2),size=(g,g),mode="bicubic",align_corners=False).permute(0,2,3,1).reshape(-1,768)])
        s.cls=nn.Parameter((SD[f"{V}.embeddings.class_embedding"]).reshape(1,1,768)); s.pos=nn.Parameter(pos[None])
        s.pre=nn.LayerNorm(768); s.post=nn.LayerNorm(768); s.p0=nn.Linear(768,768); s.p1=nn.LayerNorm(768)
        for m,n in ((s.pre,f"{V}.pre_layrnorm"),(s.post,f"{V}.post_layernorm"),(s.p0,"git.visual_projection.visual_projection.0"),(s.p1,"git.visual_projection.visual_projection.1")):
            m.weight.data=SD[n+".weight"]; m.bias.data=SD[n+".bias"]
        s.l=nn.ModuleList(VL(f"{V}.encoder.layers.{i}") for i in range(12)); s.t=nn.ModuleList(TL(f"git.encoder.layer.{i}") for i in range(6))
    def forward(s,x):
        x=s.c(x).flatten(2).transpose(1,2); x=s.pre(torch.cat([s.cls,x],1)+s.pos)
        for l in s.l: x=l(x)
        x=s.p1(s.p0(s.post(x))); K=[];W=[]
        for l in s.t: x,k,v=l(x); K.append(k); W.append(v)
        return torch.cat(K),torch.cat(W)
class Say(nn.Module):
    def __init__(s):
        super().__init__(); s.e=nn.Embedding(30522,768); s.p=nn.Embedding(1024,768); s.n=nn.LayerNorm(768,eps=1e-12); s.o=nn.Linear(768,30522)
        E="git.embeddings"; s.e.weight.data=SD[E+".word_embeddings.weight"].half(); s.p.weight.data=SD[E+".position_embeddings.weight"]; s.n.weight.data=SD[E+".LayerNorm.weight"]; s.n.bias.data=SD[E+".LayerNorm.bias"]
        s.o.weight.data=SD["output.weight"]; s.o.bias.data=SD["output.bias"]; s.t=nn.ModuleList(TL(f"git.encoder.layer.{i}") for i in range(6))
    def forward(s,tok,pos,K,W):
        x=s.n(s.e(tok).float()+s.p(pos)); A=[];B=[]
        for i,l in enumerate(s.t): x,k,v=l(x,K[i:i+1],W[i:i+1]); A.append(k); B.append(v)
        return s.o(x),torch.cat(A),torch.cat(B)
if __name__=="__main__":
    size=int(sys.argv[2]); out=sys.argv[3]; look=Look(size).eval(); say=Say().eval(); im=torch.zeros(1,3,size,size); K,W=look(im); print(K.shape)
    torch.onnx.export(look,(im,),f"{out}/look{size}.onnx",input_names=["image"],output_names=["k","v"],opset_version=17,dynamo=False)
    torch.onnx.export(say,(torch.tensor([[101]]),torch.tensor([[0]]),K,W),f"{out}/say.onnx",input_names=["tok","pos","k","v"],output_names=["logits","k2","v2"],dynamic_axes={"k":{2:"n"},"v":{2:"n"},"k2":{2:"m"},"v2":{2:"m"}},opset_version=17,dynamo=False)
