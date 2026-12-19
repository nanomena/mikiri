"""One macOS job, one caller, four fresh processes per variant."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import psutil

from compare import hands
from mikiri import MikiriLibrary
from replay import opening, draw, discard


ROOT = Path(os.environ["RUNNER_TEMP"])
PACKAGES = [line.split() for line in Path("benchmark/SHA256SUMS").read_text().splitlines()]
ORDER = ["ABDC", "BCAD", "CDBA", "DACB"]


def long_hand(players, offset):
    # Fixed tsumogiri sequence. Keep hidden opponent draws hidden.
    tiles = "1m 9m 1p 2p 3p 4p 5p 6p 7p 8p 9p 1s 2s 3s 4s 5s 6s 7s 8s 9s E S W N P F C".split()
    yield opening(players)
    for turn in range(15 * players):
        seat = turn % players
        tile = tiles[(turn * 7 + offset) % len(tiles)]
        yield draw(seat, tile if seat == 0 else "?")
        yield discard(seat, tile)


def project(lib, players, events):
    table = lib.new_projector(players = players, seat = 0, east_only = False, bot = "B")
    frames = [f for e in events if (f := table.apply(e)) is not None]
    return np.stack([f.cells for f in frames]), np.stack([f.mask for f in frames])


def rss():
    return round(psutil.Process().memory_info().rss / 2**20, 2)


def peak():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def ms(start):
    return (perf_counter_ns() - start) / 1e6


def timing(model, inputs):
    cells, masks = inputs
    ring = model.new_ring()
    w = model.info.window
    indices = np.arange(w + 64) % len(cells)
    x, y = cells[indices], masks[indices]
    model.advance(ring, x[:w], y[:w])
    samples = {}
    for size, repeats in [(1, 40), (8, 6), (64, 3)]:
        model.advance(ring, x[:size], y[:size], with_outcome = size != 1)
        samples[str(size)] = []
        for iteration in range(repeats):
            start = (iteration * size) % 64
            a, b = x[start:start + size], y[start:start + size]
            t = perf_counter_ns()
            model.advance(ring, a, b, with_outcome = size != 1)
            samples[str(size)].append(round(ms(t), 4))
    return samples


def outputs(lib, models, variant):
    arrays = {}
    for m, model in enumerate(models):
        p = model.info.players
        events = [*hands(p), *(long_hand(p, shift) for shift in (0, 5, 13))]
        for h, hand in enumerate(events):
            x, y = project(lib, p, hand)
            for size in (1, 8, 64):
                ring = model.new_ring()
                for i in range(0, len(x), size):
                    mask = y[i:i + size]
                    result = model.advance(ring, x[i:i + size], mask, with_outcome = size != 1)
                    key = f"{m}-{h}-{size}-{i}"
                    arrays[key + "/choice"] = result.probabilities[mask.sum(1) > 1].argmax(1)
                    for f in fields(result):
                        values = getattr(result, f.name)
                        if values is None:
                            continue
                        if f.name in ("logits", "probabilities", "outcome_action_probs"):
                            values = values[mask.astype(bool)]
                        assert np.isfinite(values).all(), (key, f.name)
                        arrays[key + "/" + f.name] = values
    np.savez(ROOT / f"{variant}.npz", **arrays)


def worker(variant, round_id):
    lib = MikiriLibrary(f"build/lib{variant}/libmikiri_c.dylib")
    inputs = {p: project(lib, p, long_hand(p, 0)) for p in (3, 4)}
    metrics = {"round": round_id, "variant": variant, "base": rss()}
    t = perf_counter_ns()
    with ThreadPoolExecutor(max_workers = 3) as pool:
        models = list(pool.map(lib.load_file, [ROOT / name for _, name in PACKAGES]))
    metrics.update(load_ms = ms(t), loaded = rss(), load_peak = peak())
    for model, (digest, name) in zip(models, PACKAGES):
        assert model.info.is_bf16 and model.info.model_sha256.hex() == digest, name
    t = perf_counter_ns()
    for model in models:
        x, y = inputs[model.info.players]
        model.advance(model.new_ring(), x[:1], y[:1], with_outcome = True)
    metrics.update(first_ms = ms(t), warm = rss())
    times = [timing(model, inputs[model.info.players]) for model in models]
    metrics.update(end = rss(), peak = peak(), times = times)
    (ROOT / f"{round_id}{variant}.json").write_text(json.dumps(metrics))
    print("MEASURE", json.dumps({k: v for k, v in metrics.items() if k != "times"}), flush = True)
    if round_id == "0":
        outputs(lib, models, variant)


def compare(reference, candidate):
    delta = {}
    counts = {s: [0, 0] for s in ("1", "8", "64")}
    with np.load(ROOT / f"{reference}.npz") as a, np.load(ROOT / f"{candidate}.npz") as b:
        assert a.files == b.files
        for key in a.files:
            item, field = key.split("/")
            left, right = a[key], b[key]
            if field == "choice":
                tally = counts[item.split("-")[2]]
                tally[0] += int(np.count_nonzero(left != right))
                tally[1] += len(left)
            else:
                delta[field] = max(delta.get(field, 0), float(np.abs(left - right).max()))
    print("PARITY", reference, candidate, json.dumps(dict(mismatch_total = counts, max_abs = delta)))
    return counts, delta


def run():
    for round_id, order in enumerate(ORDER):
        for variant in order:
            subprocess.run([sys.executable, __file__, variant, str(round_id)], check = True)
    lines = [
        "### Three v2612 models on one Apple Silicon runner",
        "A = main NEON, B = PR 5, C = per-call widening, D = FP32 only after load.",
        "Single-frame policy latency in ms, review throughput in frames/s, RSS in MiB.",
        "",
        "|Build|Load ms|First three calls ms|T1 p50|T1 p95|T8|T64|Loaded|Warm|After T64|Peak|",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for variant in "ABCD":
        rows = [json.loads((ROOT / f"{r}{variant}.json").read_text()) for r in range(len(ORDER))]
        stats = {key: round(float(np.median([row[key] for row in rows])), 2)
                 for key in ("base", "loaded", "warm", "end", "peak", "load_peak", "load_ms", "first_ms")}
        for size in (1, 8, 64):
            data = np.array([[model[str(size)] for model in row["times"]] for row in rows])
            stats[f"T{size}"] = dict(
                p50_ms = float(np.median(data)), p95_ms = float(np.percentile(data, 95)),
                fps = float(1000 * size / np.median(data)),
                round_ms = np.median(data, axis = (1, 2)).tolist(),
                model_ms = np.median(data, axis = (0, 2)).tolist(),
            )
        print("RESULT", variant, json.dumps(stats))
        lines.append(f"|{variant}|{stats['load_ms']}|{stats['first_ms']}|{stats['T1']['p50_ms']:.2f}|"
                     f"{stats['T1']['p95_ms']:.2f}|{stats['T8']['fps']:.1f}|{stats['T64']['fps']:.1f}|"
                     f"{stats['loaded']}|{stats['warm']}|{stats['end']}|{stats['peak']}|")
    lines += ["", "### Decisions on constructed MJAI sequences", ""]
    for a, b in ("AB", "AC", "AD", "BC", "BD"):
        counts, delta = compare(a, b)
        lines.append(f"- {a} vs {b} had {sum(v[0] for v in counts.values())} disagreements in "
                     f"{sum(v[1] for v in counts.values())} multi-action evaluations. "
                     f"Maximum absolute policy difference was {delta['probabilities']:.6g}.")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
        print(*lines, sep = "\n", file = out)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        worker(*sys.argv[1:])
