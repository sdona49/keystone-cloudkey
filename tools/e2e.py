"""Runs ON the Cloud Key: real Keystone (search, faces, plates, AI Port detector) against a mock Protect.

Nothing here talks to the real Protect console. Everything binds to 127.0.0.1.
"""
import asyncio, json, os, resource, ssl, sys, time
from pathlib import Path

import aiohttp
from aiohttp import web

STATE = Path("/bench/state")
for old in STATE.iterdir():  # start every run un-adopted
    if old.name != "models":
        import shutil
        shutil.rmtree(old) if old.is_dir() else old.unlink()


def rss() -> dict:
    out = {}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            name = (p / "comm").read_text().strip()
            pss = next((int(l.split()[1]) for l in (p / "smaps").read_text().splitlines() if l.startswith("Pss:")), 0)
            total = sum(int(l.split()[1]) for l in (p / "smaps").read_text().splitlines() if l.startswith("Pss:"))
        except (OSError, StopIteration):
            continue
        if name.startswith(("python", "postgres")):
            out[name[:8]] = out.get(name[:8], 0) + total // 1024
    return out


def free() -> int:
    d = dict(l.split(":", 1) for l in open("/proc/meminfo"))
    return sum(int(d[k].split()[0]) for k in ("MemFree", "Buffers", "Cached")) // 1024


def say(**k):
    print(json.dumps(k), flush=True)


async def main():
    t0 = time.monotonic()
    from keystone.app import KeystoneRuntime
    from keystone.config import CameraContextConfig, Config
    from keystone.embedder import CLIP_MODEL_NAME
    from keystone.tls import build_server_ssl_context, cert_fingerprint_sha256, ensure_device_certificate
    from keystone.ucp4 import decode_message, make_request, make_response
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    say(step="imports", s=round(time.monotonic() - t0, 1), rss=rss())

    video = Path("/bench/ev15.mp4").read_bytes()
    cert, key = ensure_device_certificate(Path("/bench/ctrl"), "021122334455", "127.0.0.1")
    tls = build_server_ssl_context(cert, key)
    fp = cert_fingerprint_sha256(x509.load_pem_x509_certificate(cert.read_bytes()).public_bytes(serialization.Encoding.DER))
    socks, waiting, results = {}, {}, asyncio.Queue()
    ready = {"control": asyncio.Event(), "search": asyncio.Event()}

    def handler(kind):
        async def ws(request):
            sock = web.WebSocketResponse(protocols=("ucp4",) if kind == "search" else ())
            await sock.prepare(request)
            socks[kind] = sock
            if kind == "search":
                ready[kind].set()
            async for frame in sock:
                if frame.type != aiohttp.WSMsgType.BINARY:
                    continue
                msg = decode_message(frame.data)
                if msg.header.get("action") == "timeSync":
                    a = msg.body["t0"]
                    await sock.send_bytes(make_response(msg.header["id"], {"t0": a, "t1": a + 1, "t2": a + 2}))
                    ready[kind].set()
                elif msg.header.get("type") == "response" and msg.header["id"] in waiting:
                    waiting.pop(msg.header["id"]).set_result(msg)
            return sock
        return ws

    async def export(_):
        return web.Response(body=video, content_type="video/mp4")

    async def callback(request):
        parts = {}
        if request.content_type.startswith("multipart"):
            reader = await request.multipart()
            while (part := await reader.next()) is not None:
                parts[part.name] = await part.read()
        else:
            parts["ram"] = await request.read()
        results.put_nowait((time.monotonic(), parts))
        return web.json_response({"ok": True})

    apps = {}
    for port, routes in ((17442, [web.get("/", handler("control"))]), (17443, [web.get("/wss/nl-search/v1", handler("search"))]),
                         (17444, [web.get("/internal/aiprocessors/video/export", export), web.post("/{tail:.*}", callback)])):
        app = web.Application(client_max_size=64 << 20); app.add_routes(routes)
        r = web.AppRunner(app, access_log=None); await r.setup()
        await web.TCPSite(r, "127.0.0.1", port, ssl_context=tls).start(); apps[port] = r

    cfg = Config(state_dir=STATE)
    c, d, e = cfg.controller, cfg.device, cfg.embeddings
    c.host, c.control_port, c.search_port, c.media_port = "127.0.0.1", 17442, 17443, 17444
    c.control_fingerprint = c.search_fingerprint = fp
    d.bind_host = d.advertise_ip = "127.0.0.1"; d.mgmt_port = 18080; d.discovery_enabled = False
    e.model, e.auto_download, e.threads = "mobileclip2-s0", False, 4
    e.max_objects_per_event = int(os.environ.get("OBJECTS", "8"))
    cfg.vision.provider = "disabled"
    cfg.faces.enabled, cfg.faces.detector, cfg.faces.recognizer, cfg.faces.auto_download, cfg.faces.threads = True, "scrfd_500m", "w600k_mbf", False, 4
    cfg.lpr.enabled, cfg.lpr.ocr_model, cfg.lpr.auto_download, cfg.lpr.threads = True, "cct_xs_v2", False, 4
    cfg.ffmpeg_path = "/opt/ffmpeg"
    mode = os.environ["MODE"]
    if mode == "fast":
        cfg.faces.det_size, cfg.faces.max_frames, cfg.lpr.max_frames = 320, 2, 2
    if mode == "search":
        cfg.faces.enabled = cfg.lpr.enabled = False
    cfg.web.bind_host, cfg.web.port = "127.0.0.1", 18088
    cfg.cameras = {"cam1": CameraContextConfig(name="Yard")}
    cfg.validate() if hasattr(cfg, "validate") else None
    cfg.validate_resource_tuning()

    runtime = KeystoneRuntime(cfg)
    # The cache name hashes file mtimes, so name the VM-built tag index for this host.
    index = None and runtime.search.tag_index if hasattr(getattr(runtime, "search", None), "tag_index") else None
    if index is None:
        from keystone.ram_tags import RamTagVocabulary
        from keystone.semantic_search import SemanticTagIndex
        index = SemanticTagIndex(RamTagVocabulary(), runtime.embedder, cache_dir=Path(e.model_dir))
    target = index._cache_path(sorted(index.vocab.tags))
    if not target.exists():
        import shutil
        shutil.copy("/bench/tags.npz", target)
    import functools
    spent, calls = {}, {}

    def timed(owner, name, label=None):
        inner, label = getattr(owner, name), label or name
        if asyncio.iscoroutinefunction(inner):
            async def wrapper(*args, **kw):
                b = time.monotonic()
                try:
                    return await inner(*args, **kw)
                finally:
                    spent[label] = spent.get(label, 0) + time.monotonic() - b; calls[label] = calls.get(label, 0) + 1
        else:
            def wrapper(*args, **kw):
                b = time.monotonic()
                try:
                    return inner(*args, **kw)
                finally:
                    spent[label] = spent.get(label, 0) + time.monotonic() - b; calls[label] = calls.get(label, 0) + 1
        setattr(owner, name, functools.wraps(inner)(wrapper))

    from keystone.worker import WorkerService
    from keystone.embedder import ClipOnnxEmbedder
    from keystone import face as F, lpr as LP
    for n in ("_extract_frame", "_extract_frames", "_extract_motion_frames", "_scan_faces", "_scan_plates", "_fetch_bytes", "_shadow_animals", "_classify_animal", "_post_ram_callback"):
        if hasattr(WorkerService, n):
            timed(WorkerService, n)
    timed(ClipOnnxEmbedder, "embed_image_crops"); timed(ClipOnnxEmbedder, "_run_vision")
    from keystone.ort_runtime import GuardedSession
    orig = GuardedSession.run

    def run(self, *args, **kw):
        b = time.monotonic()
        try:
            return orig(self, *args, **kw)
        finally:
            k = "model " + self.label; spent[k] = spent.get(k, 0) + time.monotonic() - b; calls[k] = calls.get(k, 0) + 1
    GuardedSession.run = run
    t = time.monotonic(); await runtime.start()
    say(step="keystone started", s=round(time.monotonic() - t, 1), rss=rss(), free_mb=free())
    try:
        # Loopback only: this client talks to the self-signed certificate Keystone just made on 127.0.0.1.
        plain = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT); plain.check_hostname = False; plain.verify_mode = ssl.CERT_NONE
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=plain)) as s:
            async with s.post("https://127.0.0.1:18080/api/adopt", json={"username": "ubnt", "password": "ubnt", "protocol": "wss",
                              "mode": 0, "token": "test-adopt-token", "hosts": ["127.0.0.1:17442"]}) as r:
                say(step="adopt", status=r.status)
        await asyncio.wait_for(ready["control"].wait(), 60); await asyncio.wait_for(ready["search"].wait(), 60)
        await runtime.embedder.prepare()
        say(step="adopted, image model loaded", vision=runtime.embedder._vision_sess.get_providers(), rss=rss())

        meta = json.loads(Path("/bench/event.json").read_text())
        for n, objects in (("warm-up", 1), ("1 object", 1), ("4 objects", 4), ("8 objects", 8)):
            rid, frame = make_request("recognizeKeyFrames", {
                "camera": "cam1", "event": f"evt_{n.replace(' ', '_')}", "ramType": "video", "postVLM": True, "channel": 0, "type": "rotating",
                "mute": True, "format": "ubv", "createEvent": False, "start": 3000, "end": 8000, "keyMoments": [4000],
                "smartDetectTypes": ["person", "vehicle"],
                "reqUrl": "/internal/aiprocessors/video/export?camera=cam1&start=3000&end=8000&format=ubv&mute=true",
                "resUrl": "/internal/aiprocessors/recognize-anything", "thumbnailMeta": meta[:objects]})
            spent.clear(); calls.clear()
            t = time.monotonic(); await socks["control"].send_bytes(frame)
            ram = None
            while ram is None:
                done, parts = await asyncio.wait_for(results.get(), 180)
                if "ram" in parts and b"thumbnailTags" in parts["ram"]:
                    ram = json.loads(parts["ram"])
            say(step=f"event: {n}", s=round(done - t, 1), embedded=sum(bool(x.get("imgEmbed")) for x in ram["thumbnailTags"]), rss=rss(), free_mb=free())
            say(profile={k: [round(v, 1), calls[k]] for k, v in sorted(spent.items(), key=lambda x: -x[1]) if v > 0.05})
            if objects == 8:
                Path("/bench/event_vectors.json").write_text(json.dumps([x.get("imgEmbed") for x in ram["thumbnailTags"]]))

        for q in ("red car", "blue car", "person with a backpack"):
            rid, frame = make_request("NL_PARSE", {"querySentence": q, "model": CLIP_MODEL_NAME})
            waiting[rid] = asyncio.get_running_loop().create_future(); fut = waiting[rid]
            t = time.monotonic(); await socks["search"].send_bytes(frame)
            msg = await asyncio.wait_for(fut, 180)
            say(step="search", q=q, s=round(time.monotonic() - t, 2), error=msg.header["errorCode"], types=msg.body.get("objectTypes"),
                tags=[x for k in msg.body.get("keyTags", []) for x in k["tags"]][:6], rss=rss())
        say(step="health", inference={k: v.get("provider") for k, v in __import__("keystone.ort_runtime").ort_runtime.inference_health().items()},
            peak_python_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, free_mb=free())
    finally:
        await runtime.stop()
        for r in apps.values():
            await r.cleanup()


asyncio.run(main())
