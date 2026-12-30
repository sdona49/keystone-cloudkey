"""Estimate how many events an hour a Cloud Key keeps up with:   python3 tools/capacity.py

A simulation, not a measurement. It plays random events through one queue with the times that real events took
(BENCHMARKS.md), and counts what is not finished within the 120 seconds that Protect waits. Each event is a snapshot and a
clip, and with speech on, six in ten also bring a sound clip.
"""
import heapq
import random


def missed(rate, descriptions, speech, hours=400):
    r, t, jobs = random.Random(1), 0, []
    while t < hours * 3600:
        t += r.expovariate(rate / 3600)
        jobs.append((t, 2, r.uniform(9, 11) if descriptions else r.uniform(1.5, 3), "event"))
        jobs.append((t + r.uniform(0, 20), 2, r.uniform(20, 38) if descriptions else r.uniform(6, 16), "event"))
        if speech and r.random() < .6:
            jobs.append((t + 10, 3, r.uniform(*speech), "speech"))
    jobs.sort()
    now, i, waiting, late, total = 0, 0, [], {}, {}
    while i < len(jobs) or waiting:
        if not waiting:
            now = max(now, jobs[i][0])
        while i < len(jobs) and jobs[i][0] <= now:
            came, order, takes, kind = jobs[i]
            heapq.heappush(waiting, (order, came, takes, kind))
            i += 1
        _, came, takes, kind = heapq.heappop(waiting)
        total[kind] = total.get(kind, 0) + 1
        left = 120 - (now - came)
        late[kind] = late.get(kind, 0) + (takes > left)
        now += max(0, min(takes, left))
    return {k: f"{100 * late[k] / n:.0f}%" for k, n in total.items()}


if __name__ == "__main__":
    for name, d, s in (("search, faces and plates", 0, None), ("and descriptions", 1, None), ("and speech on", 1, (8, 30)), ("and speech best", 1, (20, 65))):
        for rate in (10, 20, 30, 45, 60, 120, 180):
            print(f"{name}, {rate} events an hour, late: {missed(rate, d, s)}")
