"""Compare describers on COCO val2017: cap.py N MODEL...  (float models on a workstation)"""
import json, re, sys, time, random
import torch
from PIL import Image
torch.set_grad_enabled(False)
A = json.load(open("data/annotations/captions_val2017.json")); I = json.load(open("data/annotations/instances_val2017.json"))
caps, areas = {}, {}
for a in A["annotations"]: caps.setdefault(a["image_id"], []).append(a["caption"].lower())
size = {i["id"]: i["width"] * i["height"] for i in I["images"]}
for a in I["annotations"]:
    if a["category_id"] in (1, 2, 3, 4, 6, 8, 16, 17, 18, 19, 20, 21): areas.setdefault(a["image_id"], []).append((a["category_id"], a["area"] / size[a["image_id"]]))
ids = sorted(i for i in areas if max(x for _, x in areas[i]) > .01); random.Random(1).shuffle(ids); ids = ids[:int(sys.argv[1])]
STOP = set("a an the of on in at to with and or that is are was were it its his her their next near while up down over under into from by for some several two three four one very there this other each has have front back side top bottom image shows photo picture".split())
stem = lambda w: re.sub(r"(ing|es|s|ed)$", "", w) if len(w) > 4 else w
W = lambda t: {stem(w) for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP and len(w) > 2}
PERSON = {stem(w) for w in "person people man men woman women boy boys girl girls child children kid kids baby player players rider surfer skier snowboarder skateboarder group crowd family couple lady guy someone toddler".split()}
def make(name):
    from transformers import AutoProcessor, AutoModelForCausalLM, AutoModelForImageTextToText, BlipForConditionalGeneration
    if "blip" in name:
        p = AutoProcessor.from_pretrained(name); m = BlipForConditionalGeneration.from_pretrained(name).eval()
        return lambda im: p.decode(m.generate(**p(im, return_tensors="pt"), max_new_tokens=24)[0], skip_special_tokens=True)
    if "/git" in name:
        p = AutoProcessor.from_pretrained(name); m = AutoModelForCausalLM.from_pretrained(name).eval()
        return lambda im: p.batch_decode(m.generate(pixel_values=p(images=im, return_tensors="pt").pixel_values, max_new_tokens=24), skip_special_tokens=True)[0]
    p = AutoProcessor.from_pretrained(name); m = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.float32).eval()
    def f(im):
        im = im.copy(); im.thumbnail((256, 256)) if "small" in sys.argv else None
        c = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "Describe this in one short sentence: who or what is there, and what they are doing."}]}]
        x = p.apply_chat_template(c, add_generation_prompt=True, return_tensors="pt", return_dict=True, tokenize=True)
        o = m.generate(**x, max_new_tokens=40, do_sample=False); f.n = (x["input_ids"].shape[1], o.shape[1] - x["input_ids"].shape[1])
        return p.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return f
for name in sys.argv[2:]:
    if name == "small": continue
    f = make(name); t = time.time(); hit = tot = named = needs = rec = rt = 0; out = []
    for i in ids:
        c = f(Image.open(f"data/val2017/{i:012d}.jpg").convert("RGB")); w = W(c); refs = [W(r) for r in caps[i]]; u = set().union(*refs)
        hit += len(w & u); tot += len(w); common = {x for x in u if sum(x in r for r in refs) >= 3}; rec += len(w & common); rt += len(common)
        if sum(bool(r & PERSON) for r in refs) >= 3: needs += 1; named += bool(w & PERSON)
        out.append(c)
    print(f"{name}: names the person {100*named/needs:.0f}% of {needs}, words a person also used {100*hit/tot:.0f}%, main words found {100*rec/rt:.0f}%, {(time.time()-t)/len(ids):.1f} s each", getattr(f, "n", ""), flush=True)
    print(*out[:6], sep="\n", flush=True)
