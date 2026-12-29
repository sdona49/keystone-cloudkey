#!/usr/bin/python3
"""Reset button: hold 5-10 s for a factory reset like an AI Key's, 1-4 s to reboot.

Replaces Ubiquiti's handler (infctld -n), whose reset reformats the storage Keystone lives on.
"""
import select, struct, subprocess, sys, time

EVENT = struct.Struct("llHHi")
EV_KEY, RESET = 1, 0x100


def action(held, released):
    if held >= 10 or (released and held >= 5):
        return "reset"
    return "reboot" if released and held >= 1 else None


def led(name, attr, value):
    try:
        with open("/sys/class/leds/%s/%s" % (name, attr), "w") as f:
            f.write(value)
    except OSError:
        pass


def run(what):
    print("reset button: " + what, flush=True)
    if what == "reboot":
        subprocess.call(["systemctl", "reboot"])
        return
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
        print("ok")
    else:
        main("/dev/input/event0")
