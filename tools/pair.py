"""On the Cloud Key, loopback only: console A adopts, removes; factory reset; console B (new address, new certificate) adopts."""
import asyncio, json, os, signal, ssl, subprocess, sys, time
from pathlib import Path
import aiohttp
from aiohttp import web
from keystone.tls import build_server_ssl_context, ensure_device_certificate
from keystone.ucp4 import decode_message, make_request, make_response
T = Path("/tmp/pair"); S = T / "state"
def say(*a): print(*a, flush=True)

class Console:
    def __init__(self, name, ip):
        self.name, self.ip, self.control, self.search, self.sock = name, ip, asyncio.Event(), asyncio.Event(), None
        self.reset_reply = asyncio.Event()
    async def start(self):
        tls = build_server_ssl_context(*ensure_device_certificate(T / self.name, "021122334455", self.ip))
        async def control(req):
            ws = web.WebSocketResponse(); await ws.prepare(req); self.sock = ws
            async for f in ws:
                if f.type != aiohttp.WSMsgType.BINARY: continue
                m = decode_message(f.data)
                if m.header.get("action") == "timeSync":
                    a = m.body["t0"]; await ws.send_bytes(make_response(m.header["id"], {"t0": a, "t1": a+1, "t2": a+2})); self.control.set()
                elif m.header.get("type") == "response": self.reset_reply.set()
            return ws
        async def search(req):
            ws = web.WebSocketResponse(protocols=("ucp4",)); await ws.prepare(req); self.search.set()
            async for _ in ws: pass
            return ws
        self.runners = []
        for port, path, h in ((17442, "/", control), (17443, "/wss/nl-search/v1", search)):
            app = web.Application(); app.router.add_get(path, h); r = web.AppRunner(app, access_log=None); await r.setup()
            await web.TCPSite(r, self.ip, port, ssl_context=tls).start(); self.runners.append(r)

async def adopt(hosts, token):
    c = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT); c.check_hostname = False; c.verify_mode = ssl.CERT_NONE  # own loopback device
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=c)) as s:
        for _ in range(150):
            try:
                async with s.post("https://127.0.0.1:18080/api/adopt", json={"username": "ubnt", "password": "ubnt", "protocol": "wss", "mode": 0, "token": token, "hosts": hosts}) as r:
                    return r.status
            except aiohttp.ClientConnectionError: await asyncio.sleep(1)

async def main():
    phase = sys.argv[1]
    a, b = Console("A", "127.0.0.1"), Console("B", "127.0.0.2"); await a.start(); await b.start()
    p = subprocess.Popen([sys.executable, "-m", "keystone.cli", "run"], stdout=open(T / f"log-{phase}", "w"), stderr=subprocess.STDOUT)
    me = a if phase == "A" else b
    try:
        t = time.monotonic(); st = await adopt([f"{me.ip}:17442"], "tok" + phase); say(phase, "adopt HTTP", st, "after", round(time.monotonic()-t), "s")
        await asyncio.wait_for(me.control.wait(), 60); say(phase, "control connected"); await asyncio.wait_for(me.search.wait(), 90); say(phase, "search connected")
        d = json.loads((S / "device-state.json").read_text()); say(phase, "adopted", d["adopted"], "hosts", d["management"]["hosts"], "mac", d["mac"])
        say(phase, "second console refused: HTTP", await adopt(["127.0.0.1:17442"], "x"))
        if phase == "A":
            (S / "faces").mkdir(exist_ok=True); (S / "faces/person.txt").write_text("private")
            await me.sock.send_bytes(make_request("factoryReset", {})[1]); await asyncio.wait_for(me.reset_reply.wait(), 20); say("A removed it; reply received")
            rc = await asyncio.to_thread(p.wait, 90); say("Keystone exited", rc, "marker", (S / "factory-reset").exists())
    finally:
        if p.poll() is None: p.send_signal(signal.SIGTERM); p.wait(90)
asyncio.run(main())
