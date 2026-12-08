"""PAWS-Wiki official test comparison, 8,000 pairs.
Sources: part3/tables/compare/headline_test.csv and
part2/tables/embed_pool/test_results.csv (within the uploaded archives).
95% Wilson intervals reflect test-example sampling, conditional on fitted systems.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent
N = 8000
rows = [
    ('Bigram logistic regression', .58275, 0),
    ('Embed-and-pool', .56575, 0),
    ('BiGRU', .772625, 0),
    ('Qwen 2B · zero-shot', .769875, 1),
    ('Qwen 2B · 8-shot', .764375, 1),
    ('Qwen 2B · untuned, answer-token', .77425, 1),
    ('Qwen 0.8B · LoRA', .946125, 2),
    ('Qwen 2B · LoRA', .9485, 2),
]

def wilson(p, n=N, z=1.959963984540054):
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return center-half, center+half

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                     'svg.fonttype':'none','axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False})
fig, ax = plt.subplots(figsize=(9.0,5.6), dpi=180)
fig.subplots_adjust(left=.375,right=.91,top=.79,bottom=.18)
colors=plt.rcParams['axes.prop_cycle'].by_key()['color']
y=np.array([0,1,2,3.55,4.55,5.55,7.10,8.10])
for i,(label,p,g) in enumerate(rows):
    lo,hi=wilson(p)
    ax.errorbar(p*100,y[i],xerr=np.array([[p-lo],[hi-p]])*100,
                fmt='o',ms=7.5,color=colors[g],capsize=3,elinewidth=1.7,
                markeredgecolor='white',markeredgewidth=.6,zorder=3)
    ax.text(hi*100+0.9,y[i],f'{p*100:.2f}%',va='center',ha='left',
            fontsize=10.5,fontweight='semibold',color=colors[g])
ax.axvline(55.8,ls=(0,(4,3)),lw=1.2,color='0.45',zorder=1)
ax.text(55.8,-.73,'Majority baseline\n55.8%',ha='center',va='bottom',fontsize=9,color='0.35')
for yy in [2.78,6.32]:
    ax.axhline(yy, color='0.88', lw=.8)
ax.set_yticks(y,[r[0] for r in rows])
ax.tick_params(axis='y',length=0,pad=10)
ax.set_ylim(8.7,-.9)
ax.set_xlim(50,102)
ax.set_xticks(np.arange(50,101,10))
ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
ax.grid(axis='x',color='0.9',lw=.8)
ax.set_axisbelow(True)
ax.spines['bottom'].set_color('0.78')
ax.set_xlabel('Test accuracy (95% Wilson intervals)',labelpad=9)
fig.text(.065,.945,'From word counts to fine-tuned language models',fontsize=18,fontweight='bold',va='top')
fig.text(.065,.885,'PAWS-Wiki · Official test set · 8,000 sentence pairs',fontsize=11,color='0.37',va='top')
from matplotlib.lines import Line2D
handles=[Line2D([0],[0],marker='o',linestyle='',color=colors[i],label=s,markersize=7) for i,s in enumerate(['Task-specific encoders / classifiers','Untuned LLM','Fine-tuned LLM'])]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.025),ncol=3,frameon=False,fontsize=9.5,handletextpad=.35,columnspacing=1.5)
for ext in ['png','svg']:
    fig.savefig(OUT/f'figure3_model_comparison.{ext}',dpi=300,bbox_inches='tight',pad_inches=.18,facecolor='white')
