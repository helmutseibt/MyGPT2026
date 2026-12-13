"""Build the tokenizer and 3B figures from local archived logs."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).parent
base, mix, large = [Path('runs') / x for x in ('gsc-a1-baseline-2026-11-29','baseline-mixed8k-500m-h200.34m4s1','h200-wsd-edu-3b.GlAhSV-step91553')]
a,b=[json.loads((p/'data-meta.json').read_text()) for p in (base,mix)]
for k in ('source','val_source'):
    assert a[k]['sha256']==b[k]['sha256']
def evaluations(p):
    with (p/'metrics.jsonl').open() as f:
        return [r for r in map(json.loads,f) if 'val_bpb' in r]
def finish(fig,axes,name):
    for ax in axes:
        ax.tick_params(length=0,labelsize=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#dbe4e9',lw=.6)
    fig.subplots_adjust(left=.055,right=.977,top=.81,bottom=.21,wspace=.22)
    fig.savefig(root/name,dpi=300)
fig,axes=plt.subplots(1,2,figsize=(8,2.4))
for d,label,color in [(base,'4K · RTX 2080 Ti','#123d52'),(mix,'Mixed-8K · H200','#bd4717')]:
    rows=[r for r in evaluations(d) if r['step']>=6000]
    for ax,k,title in zip(axes,['val_loss','val_bpb'],['Validation loss (nats per token)','Validation bits per byte']):
        ax.plot([x['tokens']/1e6 for x in rows],[x[k] for x in rows],label=label,color=color,lw=2)
        ax.set_title(title,loc='left',size=10,weight='bold',color='#123d52')
        ax.set_xlabel('Training tokens (millions)',size=9)
axes[0].legend(loc='upper right',fontsize=8,frameon=False)
finish(fig,axes,'a1-mixed8k.png')

def plot_final_segment():
    with (large/'metrics.jsonl').open() as f:
        rows = [json.loads(line) for line in f]
    assert rows[0]['step'] == 60000 and rows[-1]['step'] == 91553
    valid = [row for row in rows if 'val_loss' in row]
    blocks = [rows[i:i+500] for i in range(1,len(rows),500)]
    fig, (loss, bpb) = plt.subplots(1,2,figsize=(8,2.52))
    loss.plot([b[-1]['step']/1000 for b in blocks],
              [sum(row['train_loss'] for row in b)/len(b) for b in blocks],
              color='#bd4717',lw=1.6,label='Train')
    for ax,key,title in [(loss,'val_loss','Loss (nats per token)'),(bpb,'val_bpb','Validation bits per byte')]:
        ax.axvspan(73.242,91.553,color='#deeeee',zorder=-1)
        ax.plot([row['step']/1000 for row in valid],[row[key] for row in valid],
                color='#006a79',lw=2,marker='o',ms=3,label='Validation')
        ax.set_title(title,loc='left',size=10,weight='bold',color='#123d52')
        ax.set_xlabel('Global update (thousands)',size=9)
    loss.legend(loc='lower left',fontsize=8,frameon=False)
    finish(fig,(loss,bpb),'a1-3b.png')

plot_final_segment()
