"""On the Cloud Key: receive N one-minute clips the way local_ai.py does, and hand each one to a child process: stress.py N"""
import os, subprocess, sys, threading, time, urllib.request
sys.path.insert(0, "/opt/local-ai"); import local_ai as L
class Echo:
    def run(self, body, waited): return {"size": len(body), "sum": sum(body[::997])}
L.JOBS = {"speech": Echo, "describe": Echo}
if sys.argv[1:] == ["speech"]: L.child("speech"); sys.exit()
L.__file__ = os.path.abspath(__file__); L.os.path.abspath = lambda p: p
s = L.ThreadingHTTPServer(("127.0.0.1", 8096), L.Handler); threading.Thread(target=s.serve_forever, daemon=True).start()
b = b'--x\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n%s\r\n--x--\r\n'; t = time.time(); n = int(sys.argv[1])
sys.stderr = open("/dev/null", "w")
for i in range(n):
    d = os.urandom(1000) * 1920 + b"y" * (i % 7); r = L.json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8096/v1/audio/transcriptions", b % d, {"Content-Type": "multipart/form-data; boundary=x"})))
    assert r == {"size": len(d), "sum": sum(d[::997])}
print(n, "clips of 1.9 MB arrived whole in %.0f s" % (time.time() - t))
