"""Menampilkan rencana pengujian dan nilai yang belum ditentukan. Tidak menjalankan simulasi."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from formation.config import expand_cases, load, undecided  # noqa: E402

cfg = load()
cases = expand_cases(cfg["scenarios"])
n_ctrl = len(cfg["controllers"])
conditions, runs = Counter(), Counter()
for c in cases:
    conditions[c.scenario] += 1
    runs[c.scenario] += c.seeds * n_ctrl

print(f"{'skenario':<17}{'kasus':>7}{'pengujian':>11}   (kontroler: {', '.join(cfg['controllers'])})")
for name in conditions:
    print(f"{name:<17}{conditions[name]:>7}{runs[name]:>11}")
print(f"{'TOTAL':<17}{len(cases):>7}{sum(runs.values()):>11}")

todo = undecided(cfg)
print(f"\nBelum ditentukan ({len(todo)})" + (":" if todo else ""))
print("\n".join(f"  - {p}" for p in todo))
