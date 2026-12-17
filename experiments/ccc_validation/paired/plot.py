"""Draw the validation interaction and error changes from scores.csv."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
root=Path(__file__).resolve().parent
s=pd.read_csv(root/'scores.csv').query("scope=='all'").set_index('arm')
ink='#152942'
muted='#496177'
teal='#006E69'
blue='#4354AF'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'xtick.color':muted,'ytick.color':muted,'svg.fonttype':'none'})
fig=plt.figure(figsize=(11.6,5.1),dpi=150)
fig.text(.045,.90,'Reasoning changes the two prompts in opposite directions',size=18,weight='bold')
fig.text(.045,.835,'DeepSeek V4.1 Flash   /   CCC validation   /   1,944 paired comments   /   21 toxic labels',color=muted,size=11)
for k,(title,field,limits,ticks) in enumerate([('Macro-F1','macro_f1',(.4,.56),[.40,.45,.50,.55]),('False positives','fp',(0,725),[0,200,400,600]),('Toxic comments detected','tp',(0,21.8),[0,7,14,21])]):
 ax=fig.add_axes([.083+.316*k,.225,.265,.475])
 ax.set_title(title,loc='left',size=12,pad=13,weight='bold')
 ax.set_xticks([0,1],['OFF','ON'],fontsize=10,weight='bold')
 ax.set_xlim(-.32,1.32)
 ax.set_ylim(*limits)
 ax.set_yticks(ticks)
 if k==0:ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
 ax.tick_params(length=0,pad=7,labelsize=10)
 ax.grid(axis='y',color='#DBE5EB',linewidth=.85)
 for sp in ax.spines.values(): sp.set_visible(False)
 for j,(prompt,color,marker) in enumerate([('minimal',blue,'o'),('v2',teal,'s')]):
  y=[s.loc[prompt+'_'+suf,field] for suf in ('off','on')]
  ax.plot([0,1],y,color=color,lw=2.4,marker=marker,ms=7,label=['Minimal','V2 policy'][j],zorder=3)
  for i,v in enumerate(y):
   high=(j==1 if k==0 else j==0)
   ax.annotate(f'{v:.3f}' if k==0 else str(int(v)),(i,v),xytext=(0,8 if high else -9),textcoords='offset points',ha='center',va='bottom' if high else 'top',fontsize=10,color=color,weight='bold')
fig.legend(*ax.get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.035,.024),frameon=False,ncol=2,fontsize=10.5)
fig.text(.95,.064,'All four conditions include the parent comment.',ha='right',color=muted,size=10)
for ext in ['png','svg']: fig.savefig(root/('DeepSeek_Interaction.'+ext),dpi=200)
