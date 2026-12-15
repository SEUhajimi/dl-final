"""Progress table of all experiments -> stdout and STATUS.md.  python tools/status.py [--loop SECONDS]"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import EXPERIMENTS  # noqa: E402

ORDER = ["E0", "E4", "E3", "E2", "E4b", "E4c", "E3b", "E1", "E6", "E5"]
LINE = re.compile(r"(\d\d:\d\d:\d\d) \[.*?\] step +(\d+) +active +(\d+) +(\d+)s +.*test_acc \[([\d.]+),([\d.]+)\]")


def group_rows():
    rows = []
    for exp in ORDER:
        try:
            groups = EXPERIMENTS[exp]()
        except SystemExit:
            groups = []
        for name, g, members in groups:
            d = ROOT / "runs" / exp / name
            n = len(members)
            if (d / "done.json").exists():
                info = json.loads((d / "done.json").read_text())
                ok = sum(1 for f in (d / "members").glob("*.json")
                         if json.loads(f.read_text())["t_grok"] is not None)
                rows.append((exp, name, "done", f"{info['seconds'] / 60:.0f} min", f"{ok}/{n} grokked"))
            elif (d / "log.txt").exists():
                last = [m for m in map(LINE.search, (d / "log.txt").read_text().splitlines()) if m]
                if last:
                    t, step, active, sec, lo, hi = last[-1].groups()
                    step, active, sec = int(step), int(active), int(sec)
                    rows.append((exp, name, "running",
                                 f"step {step}/{g.steps} ({100 * step / g.steps:.0f}%), {sec / 60:.0f} min so far",
                                 f"{n - active}/{n} finished, test acc {lo}-{hi} (log {t})"))
                else:
                    rows.append((exp, name, "running", "starting", ""))
            else:
                rows.append((exp, name, "pending", "", f"{n} members"))
    return rows


def render():
    rows = group_rows()
    done = sum(r[2] == "done" for r in rows)
    out = [f"# Experiment status — updated {time.strftime('%Y-%m-%d %H:%M')}", "",
           f"{done}/{len(rows)} groups done.", "",
           "| exp | group | state | progress | detail |", "|---|---|---|---|---|"]
    out += [f"| {e} | {g} | {'✅ done' if s == 'done' else '⏳ running' if s == 'running' else '· pending'} | {p} | {x} |"
            for e, g, s, p, x in rows]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    loop = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--loop" else 0
    while True:
        text = render()
        (ROOT / "STATUS.md").write_text(text, encoding="utf-8")
        if not loop:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            print(text)
            break
        time.sleep(loop)
