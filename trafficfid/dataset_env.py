"""Set TF_SPD / TF_WEEKS from the metadata stored in a dataset .npz BEFORE trafficfid.config is
imported. Every run script calls set_from_argv() as its first statement."""
import os
import sys
import numpy as np


def set_from_path(path):
    try:
        d = np.load(path, allow_pickle=True)
    except Exception:
        return
    if "slots_per_day" in d.files:
        os.environ["TF_SPD"] = str(int(d["slots_per_day"]))
    if "period" in d.files:
        os.environ["TF_PERIOD"] = str(int(d["period"]))
    if "n_weeks" in d.files:
        os.environ["TF_WEEKS"] = str(int(d["n_weeks"]))


def set_from_argv():
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == "--data" and i + 1 < len(argv):
            set_from_path(argv[i + 1])
        elif a.startswith("--data="):
            set_from_path(a.split("=", 1)[1])
