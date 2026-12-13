"""Run from the project root using the two archived metrics files."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

paths = [Path("runs") / p for p in ("gsc-a1-baseline-2026-11-29", "baseline-wsd-500m-h200.WMbfRO")]
fig, (lr, gap) = plt.subplots(1, 2, figsize=(8, 2.85))
scores = []
for path, label, colour in zip(paths, ["Cosine · RTX 2080 Ti", "WSD · H200"], ["#123d52", "#bd4717"]):
    with (path / "metrics.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    assert len(rows)==30519 and rows[-1]["tokens"]==500006912
    scores.append({r["step"]:r["val_bpb"] for r in rows if "val_bpb" in r})
    lr.plot([r["step"]/1000 for r in rows[1:]], [1000*r["lr"] for r in rows[1:]], label=label, color=colour,lw=2)
    print(label, min(scores[-1].items(),key=lambda x:x[1]))
assert scores[0].keys()==scores[1].keys()
steps = [k for k in scores[0] if k>=23000]
delta = [scores[1][k]-scores[0][k] for k in steps]
gap.axhline(0,color="#123d52",lw=1)
gap.plot([k/1000 for k in steps],delta,color="#bd4717",marker="o",ms=4,lw=1.7)
gap.set_ylim(-.014,.078)
gap.annotate("−0.00386", (30.518,delta[-1]),xytext=(27,-.011),fontsize=9,color="#92350e")
lr.legend(loc="lower left",fontsize=8,frameon=False)
lr.set_ylim(-.04,1.08)
for ax,title in zip([lr,gap],["Learning rate (× 10⁻³)","Late validation gap (WSD − cosine, BPB)"]):
    ax.axvspan(24.415,30.518,color="#e1eff0",zorder=-1)
    ax.set_title(title,loc="left",color="#123d52",weight="bold",size=10)
    ax.set_xlabel("Training step (thousands)",size=9)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",color="#bdcdd2",linewidth=.45)
    ax.tick_params(length=0,labelsize=8)
fig.subplots_adjust(left=.05,right=.98,bottom=.19,top=.85,wspace=.22)
fig.savefig(Path(__file__).with_name("a1-wsd.png"),dpi=300)
