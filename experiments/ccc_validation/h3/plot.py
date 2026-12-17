"""Render the validation figure from aggregate results only."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import pandas as pd
import numpy as np

here = Path(__file__).resolve().parent
def read(name):
    return pd.read_csv(here/'tables'/(name+'.csv'))

blue, teal, orange, ink, faint = '#31547A', '#007568', '#AD4A18', '#152F40', '#526874'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
                     'axes.labelcolor':ink,'xtick.color':faint,'ytick.color':ink,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#C7D3D9','pdf.fonttype':42})
fig=plt.figure(figsize=(13,5.45),facecolor='white')
a=fig.add_axes([.152,.205,.307,.55])
b=fig.add_axes([.569,.205,.397,.55])
fig.text(.025,.9,'A   Standalone H3 vs. Toxic-BERT',fontsize=15,weight='bold')
fig.text(.025,.837,'Macro-F1 difference on the same 1,898 replies',color=faint)
fig.text(.523,.9,'B   Errors at different recall levels',fontsize=15,weight='bold')
fig.text(.523,.837,'Full validation set of 1,950 replies, including 22 positives',color=faint)
q=read('paired').query("scope=='common_six' and right=='bert_0.50'")
a.set_xlim(-.135,.073)
a.axvline(0,color=ink,lw=1.2,ls='--',zorder=1)
a.set_xticks([-.12,-.08,-.04,0,.04])
a.set_ylim(-.6,5.6)
a.set_yticks(np.arange(6)[::-1],['DeepSeek off','DeepSeek on','Qwen off','Qwen on','Astra low','Astra medium'])
a.tick_params(axis='y',length=0,pad=10)
for i,r in enumerate(q.itertuples()):
    col=teal if r.left=='astra-low' else blue
    a.plot([r.lo95,r.hi95],[5-i]*2,color=col,lw=2.25,solid_capstyle='round')
    a.scatter([r.delta],[5-i],s=74,color=col,edgecolors='white',zorder=3)
a.set_xlabel('Difference vs. cutoff 0.50',labelpad=8)
a.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
for ax in (a,b):
    ax.grid(axis='x',lw=.7,color='#DFE7EA')
    ax.set_axisbelow(True)
    ax.tick_params(axis='x',length=0,pad=7)
front=read('threshold_frontier').query('9<=tp<=16')
b.plot(front.fp,front.tp,color='#99AEBD',lw=2,marker='o',ms=6,zorder=2)
b.set_xlim(0,120)
b.set_xticks(range(0,121,20))
b.set_ylim(8.65,16.65)
b.set_yticks(range(9,17))
b.tick_params(axis='y',length=0,pad=6)
b.set_xlabel('False positives',labelpad=8)
b.set_ylabel('True positives',labelpad=8)
hr=read('bands').query("band=='45-65' and reviewer=='astra-low' and base=='bert_0.50'").iloc[0]
assert (hr.tp,hr.fp,hr.min_fp_at_same_tp)==(14,57,83)
for x,y,c,lab,dx,dy in [(15,11,blue,'Cutoff 0.87',9,-3),(78,13,blue,'Cutoff 0.50',8,-6),
                         (57,14,teal,'Astra low review',-110,9),(83,14,orange,'Cutoff 0.467585',6,5)]:
    b.scatter([x],[y],s=95,color=c,edgecolors='white',zorder=4)
    b.annotate(lab,(x,y),xytext=(dx,dy),textcoords='offset points',size=10,color=c,weight='bold')
b.annotate('',xy=(58,14),xytext=(82,14),arrowprops=dict(arrowstyle='->',lw=1.6,color=teal))
b.text(70,14.26,'26 fewer',ha='center',fontsize=10,color=teal)
fig.text(.025,.036,'Lines show 95% paired intervals from 50,000 group resamples.',size=9.8,color=faint)
fig.text(.523,.036,'Gray marks give the fewest false flags at each attainable TP count shown.',size=9.8,color=faint)
fig.savefig(here/'comparison.png',dpi=156)
