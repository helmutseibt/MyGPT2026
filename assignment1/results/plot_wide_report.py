"""Run from the repository root to refresh the attention report figure and BPB rows."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

paths = ['gsc-a1-baseline-2026-11-29', 'heads16x64-fineweb-500m.pVRtRh-complete',
         'heads16x64-fineweb-500m-h200.63GND3']
fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.95))
scores = []
for name, label, colour, line in zip(paths, ['8×64 · RTX 2080 Ti','16×64 · RTX 2080 Ti','16×64 · H200 (reference)'],
                                     ['#234662','#c24b11','#008778'],['-','--',':']):
    folder = Path('runs') / name
    with (folder / 'metrics.jsonl').open() as f:
        rows = [json.loads(row) for row in f]
    assert len(rows)==30519 and all(r['step']==i and r['tokens']==i*16384 for i,r in enumerate(rows))
    vals = [r for r in rows if 'val_bpb' in r]
    score = {r['tokens']:r['val_bpb'] for r in vals}
    scores.append(score)
    print(label, 'last step',rows[-1]['step'],'tokens',rows[-1]['tokens'],'best so far',min(score.values()))
    kw = dict(color=colour,ls=line,lw=1.65,label=label)
    if len(scores)<3:
        chunks = [rows[i:i+250] for i in range(1,len(rows),250)]
        axes[0].plot([b[-1]['tokens']/1e6 for b in chunks],
                     [sum(x['train_loss'] for x in b)/len(b) for b in chunks],**kw)
        axes[1].plot([r['tokens']/1e6 for r in vals],[r['val_loss'] for r in vals],**kw)
    else:
        kw['lw']=1.2
    axes[2].plot([t/1e6 for t in score if t>=98304000],[v for t,v in score.items() if t>=98304000],**kw)
for i,(ax,title) in enumerate(zip(axes,['Training loss','Validation loss','Validation BPB from 98M'])):
    ax.set_title(title,loc='left',size=10,weight='bold',color='#123d52')
    ax.tick_params(length=0,labelsize=8)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#dbe4e9')
    ax.set_xlim(90 if i==2 else -4,510)
    ax.set_xticks(range(100 if i==2 else 0,501,100))
    ax.set_xlabel('Training tokens (millions)',size=8)
fig.legend(*axes[2].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=9)
fig.subplots_adjust(left=.04,right=.98,top=.75,bottom=.18,wspace=.31)
fig.savefig(Path(__file__).with_name('a1-wide-curves.png'),dpi=300)
common = sorted((scores[0].keys() & scores[1].keys()) - {0})
print('Lower BPB:',sum(scores[1][k]<scores[0][k] for k in common),'of',len(common))
for t in sorted({98304000,196608000,294912000,376832000,500006912,common[-1]}):
    print('|', ' | '.join([f'{t:,}']+[f'{s[t]:.6f}' if t in s else '—' for s in scores]),'|')
