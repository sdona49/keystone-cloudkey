#!/usr/bin/python3
"""Reset button and light. Hold 5-10 s for a factory reset like an AI Key's, 1-4 s to reboot.
The light is blue while Protect has adopted Keystone and white while it has not; a reset flashes white.

Replaces Ubiquiti's handler (infctld -n), whose reset reformats the storage Keystone lives on.
"""
import http.client, select, struct, subprocess, sys, threading, time

EVENT = struct.Struct("llHHi")
EV_KEY, RESET = 1, 0x100
LEDS = "/sys/class/leds"
METRICS = ("127.0.0.1", 8088)
POLL = 5
GRACE = 180  # Keystone does not answer while it restarts; keep the colour that long before going white
light = threading.Lock()  # held during a reset, so the light only has one writer


def action(held, released):
    if held >= 10 or (released and held >= 5):
        return "reset"
    return "reboot" if released and held >= 1 else None


def led(name, attr, value):
    try:
        with open("%s/%s/%s" % (LEDS, name, attr), "w") as f:
            f.write(value)
    except OSError:
        pass


def show(colour):
    for name in sorted(("blue", "white"), key=lambda n: n == colour):  # the other one off first
        value = "255" if name == colour else "0"
        try:
            with open("%s/%s/brightness" % (LEDS, name)) as f:
                same = f.read().strip() == value
        except OSError:
            continue
        if not same:
            led(name, "trigger", "none")
            led(name, "brightness", value)


def adopted():
    """True or False, or None when Keystone does not answer."""
    conn = http.client.HTTPConnection(METRICS[0], METRICS[1], timeout=3)
    try:
        conn.request("GET", "/metrics")
        for line in conn.getresponse().read().decode("utf-8", "replace").splitlines():
            if line.startswith("keystone_adopted "):
                return float(line.split()[1]) == 1
    except (OSError, ValueError, IndexError, http.client.HTTPException):
        pass
    finally:
        conn.close()
    return None


def colour(state, silent):
    if state is None:
        return "white" if silent >= GRACE else None  # None: leave the light as it is
    return "blue" if state else "white"


def watch():
    answered = time.monotonic()
    while True:
        with light:
            state = adopted()
            now = time.monotonic()
            if state is not None:
                answered = now
            want = colour(state, now - answered)
            if want:
                show(want)
        time.sleep(POLL)


def run(what):
    print("reset button: " + what, flush=True)
    if what == "reboot":
        subprocess.call(["systemctl", "reboot"])
        return
    with light:
        led("blue", "brightness", "0")
        led("white", "trigger", "timer")  # flashing white: the reset has started
        open("/srv/keystone/root/var/lib/keystone/factory-reset", "a").close()
        subprocess.call(["systemctl", "restart", "keystone"])
        led("white", "trigger", "none")  # steady white: ready to adopt
        led("white", "brightness", "255")


def main(path):
    pressed = None
    with open(path, "rb", buffering=0) as dev:
        while True:
            wait = None if pressed is None else max(0, pressed + 10 - time.monotonic())
            what = None
            if select.select([dev], [], [], wait)[0]:
                _, _, kind, code, value = EVENT.unpack(dev.read(EVENT.size))
                if kind != EV_KEY or code != RESET:
                    continue
                if value == 1:
                    pressed = time.monotonic()
                elif value == 0 and pressed is not None:
                    what, pressed = action(time.monotonic() - pressed, True), None
            elif pressed is not None:
                what, pressed = action(time.monotonic() - pressed, False), None
            if what:
                run(what)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        got = [action(*a) for a in ((0.3, True), (2, True), (6, False), (6, True), (10, False))]
        assert got == [None, "reboot", None, "reset", "reset"], got
        got = [colour(*c) for c in ((True, 0), (False, 0), (None, 60), (None, GRACE))]
        assert got == ["blue", "white", None, "white"], got
        print("ok")
    elif sys.argv[1:] == ["--white"]:  # when the service stops, as on uninstall
        show("white")
    else:
        threading.Thread(target=watch, daemon=True).start()
        main("/dev/input/event0")
