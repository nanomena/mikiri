import sys

import numpy as np

from mikiri import MikiriLibrary
from packages import manifest, package
from replay import opening, draw, session


def project(model, events, warm):
    seat = session(model)
    for event in events[:-1]:
        if warm:
            seat.apply_and_project(event)
        else:
            seat.apply_event_only(event)
    return seat.apply_and_project(events[-1])[2]


raw = package(manifest(4, matrix_dtype = "fp32", outcome = True))
base, pr = [MikiriLibrary(path).load_bytes(raw) for path in sys.argv[1:]]
deal = opening(4)
deal["tehais"][0] = "1m 2m 3m 4p 5p 6p 1s 2s 3s E E E P".split()
for ending in ["hora", "ryukyoku"]:
    for reveal in [14, 13]:
        final = {"type": ending, "tehais": [deal["tehais"][0] + ["P"] * (reveal - 13), None, None, None]}
        if ending == "hora":
            final.update(actor = 0, target = 0, pai = "P")
        events = [deal, draw(0, "P"), final]
        old_warm, old_cold, new_warm, new_cold = [
            project(model, events, warm) for model in [base, pr] for warm in [True, False]
        ]
        np.testing.assert_array_equal(new_cold, old_cold)
        np.testing.assert_array_equal(new_warm, new_cold)
        print(ending, reveal, "tiles in reveal; differing warm vs cold cells on base / PR:",
              np.count_nonzero(old_warm != old_cold), np.count_nonzero(new_warm != new_cold))
