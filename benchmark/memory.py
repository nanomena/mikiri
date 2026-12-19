"""Follow-up on retained RSS. Allocator relief happens only after the warm readings."""

import ctypes as ct
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import sleep

from measure import ROOT, PACKAGES, MikiriLibrary, long_hand, project

probe = ct.CDLL("build/memory.dylib")
probe.snapshot.argtypes = [ct.POINTER(ct.c_uint64)]
probe.snapshot.restype = ct.c_int
probe.pressure_relief.argtypes = []
probe.pressure_relief.restype = ct.c_size_t


def record(variant, stage):
    values = (ct.c_uint64 * 5)()
    assert probe.snapshot(values) == 0
    metrics = [round(v / 2**20, 2) for v in values]
    print("MEMORY", variant, stage, json.dumps(metrics), flush = True)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
        print("|", variant, stage, *metrics, "", sep = "|", file = out)


def worker(variant):
    lib = MikiriLibrary(f"build/lib{variant}/libmikiri_c.dylib")
    inputs = {p: project(lib, p, long_hand(p, 0)) for p in (3, 4)}
    record(variant, "initial")
    with ThreadPoolExecutor(max_workers = 3) as pool:
        models = list(pool.map(lib.load_file, [ROOT / name for _, name in PACKAGES]))
    record(variant, "loaded")

    def warm():
        for model in models:
            x, y = inputs[model.info.players]
            model.advance(model.new_ring(), x[:1], y[:1], with_outcome = True)

    warm()
    record(variant, "warm")
    sleep(2)
    record(variant, "idle")
    print("RELIEF", variant, probe.pressure_relief() / 2**20, flush = True)
    record(variant, "after relief")
    warm()
    record(variant, "warm again")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            print("### Memory diagnostic in MiB", file = out)
            print("A = NEON, B = PR 5, C = per-call widening, D = load-time FP32 conversion.", file = out)
            print("Each fresh process calls malloc_zone_pressure_relief once after idle. "
                  "The original speed benchmark uses no relief calls.\n", file = out)
            print("|Build|Stage|RSS|Physical footprint|Malloc in use|Malloc allocated|Reusable|", file = out)
            print("|---|---|---|---|---|---|---|", file = out)
        for variant in "ABCD":
            subprocess.run([sys.executable, __file__, variant], check = True)
    else:
        worker(sys.argv[1])
