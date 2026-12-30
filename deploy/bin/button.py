#!/usr/bin/python3
"""Reset button and light. Hold 5-10 s for a factory reset like an AI Key's, 1-4 s to reboot.
The light is white until Protect adopts Keystone, then pulses blue until Protect sends the first camera event, and is
steady blue from then on. A reset flashes white.

Replaces Ubiquiti's handler (infctld -n), whose reset reformats the storage Keystone lives on.
"""
import http.client, os, select, struct, subprocess, sys, threading, time

EVENT = struct.Struct("llHHi")
EV_KEY, RESET = 1, 0x100
LEDS = "/sys/class/leds"
METRICS = ("127.0.0.1", 8088)
# Left here at the first camera event. A factory reset erases it with the rest of Keystone's state.
SEEN = "/srv/keystone/root/var/lib/keystone/first-event-seen"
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


def lit(name):
    with open("%s/%s/brightness" % (LEDS, name)) as f:
        return f.read().strip() != "0"


def show(colour):
    for name in sorted(("blue", "white"), key=lambda n: n == colour):  # the other one off first
        try:
            if lit(name) == (name == colour):
                continue
        except OSError:
            continue
        led(name, "trigger", "none")
        led(name, "brightness", "255" if name == colour else "0")


def blink(name, dark):
    """One dark moment. Not the kernel's timer: this driver reports the light as on all the time it runs."""
    led(name, "brightness", "0")
    time.sleep(dark)
    led(name, "brightness", "255")


def rest(pulse):
    """Wait for the next look at Keystone."""
    if not pulse:
        return time.sleep(POLL)
    for _ in range(3):
        time.sleep(1.1)
        with light:
            try:
                if lit("white"):  # a reset came in between
                    return
            except OSError:
                pass
            blink("blue", 0.7)


def read(metrics):
    """Whether Keystone is adopted (None when it does not say), and whether Protect sent a camera event since it started."""
    adopted, event = None, False
    for line in metrics.splitlines():
        if line.startswith("keystone_adopted "):
            adopted = float(line.split()[1]) == 1
        elif line.startswith('keystone_controller_commands_total{command="recognizeKeyFrames"}'):
            event = float(line.split()[1]) > 0
    return adopted, event


def ask():
    conn = http.client.HTTPConnection(METRICS[0], METRICS[1], timeout=3)
    try:
        conn.request("GET", "/metrics")
        return read(conn.getresponse().read().decode("utf-8", "replace"))
    except (OSError, ValueError, IndexError, http.client.HTTPException):
        return None, False
    finally:
        conn.close()


def colour(adopted, seen, silent):
    if adopted is None:
        return "white" if silent >= GRACE else None  # None: leave the light as it is
    return "white" if not adopted else "blue" if seen else "blue pulse"


def watch():
    answered = time.monotonic()
    pulse = False
    while True:
        with light:
            adopted, event = ask()
            now = time.monotonic()
            if adopted is not None:
                answered = now
            seen = os.path.exists(SEEN)
            if adopted and event and not seen:
                try:
                    open(SEEN, "a").close()
                except OSError:
                    pass
                seen = True
            want = colour(adopted, seen, now - answered)
            if want:
                show(want.split()[0])
                pulse = want == "blue pulse"
        rest(pulse)


def run(what):
    print("reset button: " + what, flush=True)
    if what == "reboot":
        subprocess.call(["systemctl", "reboot"])
        return
    with light:
        show("white")
        open("/srv/keystone/root/var/lib/keystone/factory-reset", "a").close()
        restart = subprocess.Popen(["systemctl", "restart", "keystone"])
        while restart.poll() is None:  # flashing white: the reset has started. Steady white: ready to adopt
            blink("white", 0.4)
            time.sleep(0.4)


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
        got = [colour(*c) for c in ((True, True, 0), (True, False, 0), (False, True, 0), (None, True, 60), (None, True, GRACE))]
        assert got == ["blue", "blue pulse", "white", None, "white"], got
        got = [read(m) for m in ("", "keystone_adopted 0\n", 'keystone_adopted 1\nkeystone_controller_commands_total{command="RequestAI"} 3',
                                 'keystone_controller_commands_total{command="recognizeKeyFrames"} 2\nkeystone_adopted 1')]
        assert got == [(None, False), (False, False), (True, False), (True, True)], got
        print("ok")
    elif sys.argv[1:] == ["--white"]:  # when the service stops, as on uninstall
        show("white")
    else:
        threading.Thread(target=watch, daemon=True).start()
        main("/dev/input/event0")
