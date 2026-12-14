"""Loading saved runs: runs/<EXP>/<group>/members/<name>.{json,npz}."""
import json
from pathlib import Path

import numpy as np


def load_members(exp_dir, group=None):
    """List of dicts: summary json fields + 'hist' (npz arrays) + 'group_name'."""
    out = []
    for gdir in sorted(Path(exp_dir).iterdir()):
        if not gdir.is_dir() or (group and gdir.name != group):
            continue
        for js in sorted((gdir / "members").glob("*.json")):
            r = json.loads(js.read_text())
            r["hist"] = dict(np.load(js.with_suffix(".npz")))
            r["group_name"] = gdir.name
            r["name"] = js.stem
            out.append(r)
    return out


def censored(t, cap):
    """Step value for plotting/aggregating: never-reached thresholds become the cap (reported as '>cap')."""
    return cap if t is None else t
