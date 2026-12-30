"""On the VM: does a search still work when half the saved pictures were made at 192 and the rest at 256? Same photos as clipq.py"""
import re; src = open("r2/lab/clipq.py").read().replace("sys.argv[2:]", "['S0x192@192','S0x256@256']")
src = re.sub(r"        sim = .*?flush=True\)\n", "        V = globals().setdefault('V', []); V.append(n(np.array(I))); TT = n(np.array(T))\n", src, flags=re.S); exec(src)
def top(I): sim = TT @ I.T; r = (sim > np.diag(sim)[:, None]).sum(1); return f"right photo first {100*np.mean(r<1):.1f}%, in the top 5 {100*np.mean(r<5):.1f}%"
g = np.random.default_rng(0)
print("192:", top(V[0])); print("256:", top(V[1]))
for _ in range(3): k = g.random(N) < .5; print("half of each:", top(np.where(k[:, None], V[0], V[1])))
print("same photo at both sizes, likeness:", (V[0] * V[1]).sum(1).mean())
