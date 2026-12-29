"""controller.host: auto adopts like a factory-default AI Key."""

import asyncio
import os
import signal

import aiohttp
import pytest
from test_control import _answer_timesync, _control_fixture, _post_adopt, _wait_until

from keystone.app import KeystoneRuntime
from keystone.config import Config
from keystone.control import controller_hostname


@pytest.mark.parametrize(
    ("entry", "host"),
    [
        ("192.0.2.10:7442", "192.0.2.10"),
        ("192.0.2.10", "192.0.2.10"),
        ("wss://console.example:7442", "console.example"),
        ("[2001:db8::1]:7442", "2001:db8::1"),
        ("", ""),
        (None, ""),
        ("[bad", ""),
    ],
)
def test_controller_hostname(entry, host):
    assert controller_hostname(entry) == host


def test_auto_host_config(tmp_path, monkeypatch):
    monkeypatch.setattr("keystone.config.detect_local_ip", lambda _host: "192.0.2.5")
    cfg = Config(state_dir=tmp_path)
    cfg.controller.host = "auto"
    cfg.resolve_defaults()
    assert cfg.controller.learn_host and cfg.controller.host == ""
    assert cfg.device.advertise_ip == "192.0.2.5"

    monkeypatch.setattr("keystone.config.detect_local_ip", lambda _host: "127.0.0.1")
    offline = Config(state_dir=tmp_path)
    offline.controller.host = "auto"
    with pytest.raises(ValueError, match="no network address"):
        offline.resolve_defaults()

    aiport = Config(state_dir=tmp_path)
    aiport.controller.host = "auto"
    aiport.aiport.enabled = True
    aiport.device.enabled = False
    with pytest.raises(ValueError, match="needs the AI Key"):
        aiport.resolve_defaults()


async def test_ai_port_waits_for_the_console_that_adopts_the_ai_key(tmp_path, monkeypatch):
    monkeypatch.setattr("keystone.config.detect_local_ip", lambda _host: "127.0.0.1")
    monkeypatch.setattr("keystone.app.load_or_pin_fingerprint", lambda *_a, **_k: ("0" * 64, True))
    started, killed = [], []

    class FakePort:
        mac, adopted, advertise_ip = "00005E005301", False, "127.0.0.1"

        def __init__(self, *_args, **_kwargs):
            pass

        async def start(self):
            started.append(True)

        async def stop(self):
            return True

        async def wait_for_detection_idle(self, *_args):
            return True

        def get_discovery_info(self):
            return {}

    monkeypatch.setattr("keystone.app.AiPortService", FakePort)
    monkeypatch.setattr("keystone.app.os.kill", lambda *args: killed.append(args))

    monkeypatch.setattr("keystone.app.AI_PORT_RESTART_S", 0)

    async def run(host, check):
        cfg = Config(state_dir=tmp_path)
        cfg.controller.host = "auto"
        cfg.device.advertise_ip = cfg.device.bind_host = "127.0.0.1"
        cfg.device.mgmt_port = 0
        cfg.aiport.enabled = True
        cfg.embeddings.enabled = cfg.faces.enabled = cfg.web.enabled = False
        cfg.vision.provider = "disabled"
        app = KeystoneRuntime(cfg)
        app.store.state["management"] = {"hosts": [f"{host}:7442"]} if host else None
        await app.start()
        try:
            await check(app)
        finally:
            await app.stop()

    async def waits(app):
        assert app.aiport is None and not started
        await app.control.on_controller_learned("1" * 64)
        await asyncio.sleep(0.05)
        assert killed == [(os.getpid(), signal.SIGTERM)]

    async def runs(app):
        assert started and app.config.controller.host == "127.0.0.1"
        await app.control.on_controller_learned("1" * 64)
        await asyncio.sleep(0.05)
        assert len(killed) == 1

    await run("", waits)
    await run("127.0.0.1", runs)


async def test_first_console_to_adopt_is_learned_and_then_kept(tmp_path):
    adopted = asyncio.Event()
    learned = []

    async def ws_handler(request):
        ws = aiohttp.web.WebSocketResponse()
        await ws.prepare(request)
        await _answer_timesync(ws)
        adopted.set()
        async for _ in ws:
            pass
        return ws

    async def on_learned(fingerprint):
        learned.append(fingerprint)

    async with _control_fixture(tmp_path, ws_handler) as (ctrl, cfg):
        real_pin, ctrl.expected_fingerprint = ctrl.expected_fingerprint, "0" * 64
        ctrl.on_controller_learned = on_learned
        cfg.controller.learn_host, cfg.controller.host = True, ""
        # Pins left by an earlier console must not block a new one.
        (cfg.state_dir / "controller-control.sha256").write_text("1" * 64)
        (cfg.state_dir / "controller-search.sha256").write_text("1" * 64)
        await ctrl.start()

        assert await _post_adopt(cfg, token="first") == 200
        await asyncio.wait_for(adopted.wait(), timeout=5)
        await _wait_until(lambda: ctrl.store.adopted)
        assert cfg.controller.host == ctrl.store.controller_host == "127.0.0.1"
        assert learned == [real_pin]
        assert not (cfg.state_dir / "controller-search.sha256").exists()

        # Once adopted, only that console may talk to it.
        cfg.controller.host = "192.0.2.10"
        assert await _post_adopt(cfg, token="other") == 403
        assert await _post_adopt(cfg, token="other", path="/api/readopt") == 403


async def test_unreachable_console_leaves_the_device_adoptable(tmp_path):
    async def ws_handler(request):
        raise AssertionError("must not connect")

    async with _control_fixture(tmp_path, ws_handler) as (ctrl, cfg):
        cfg.controller.learn_host, cfg.controller.host = True, ""
        cfg.controller.control_port = 1  # nothing listens here
        assert await _post_adopt(cfg, token="t") == 400
        assert cfg.controller.host == "" and "management" not in ctrl.store.state


async def test_old_console_polling_cannot_block_adoption(tmp_path):
    """After a button reset the old console keeps polling with its old password."""

    async def ws_handler(request):
        ws = aiohttp.web.WebSocketResponse()
        await ws.prepare(request)
        await _answer_timesync(ws)
        async for _ in ws:
            pass
        return ws

    async with _control_fixture(tmp_path, ws_handler) as (ctrl, cfg):
        cfg.controller.learn_host, cfg.controller.host = True, ""
        await ctrl.start()
        for _ in range(8):
            ctrl._auth_limiter.record_failure("127.0.0.1")
        assert await _post_adopt(cfg, token="t") == 200
        await _wait_until(lambda: ctrl.store.adopted)

        # Once adopted, password guessing is limited as before.
        for _ in range(8):
            ctrl._auth_limiter.record_failure("127.0.0.1")
        assert await _post_adopt(cfg, token="t") == 429


async def test_repin_keeps_the_index_build_running(tmp_path):
    """A new device is adopted while it still builds its word index, which takes many minutes."""
    from types import SimpleNamespace

    from keystone.search import SearchService

    search = SearchService.__new__(SearchService)
    search.config = Config(state_dir=tmp_path)
    search.client_ssl_context = None
    search.search_fingerprint, search.media_fingerprint = "1" * 64, "1" * 64
    search._lifecycle_lock = asyncio.Lock()
    old_search, old_media = aiohttp.ClientSession(), aiohttp.ClientSession()
    search._session, search._media_session = old_search, old_media
    search._warmup_task = build = asyncio.create_task(asyncio.sleep(60))
    search.semantic_index = SimpleNamespace()
    try:
        await asyncio.wait_for(search.repin("2" * 64), timeout=1)
        assert not build.done()
        assert old_search.closed and old_media.closed
        assert search._session is None and not search._media_session.closed
        assert search.search_fingerprint is None and search.media_fingerprint == "2" * 64
    finally:
        build.cancel()
        await search._media_session.close()
