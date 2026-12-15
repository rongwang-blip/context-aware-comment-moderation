from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
a=pd.read_csv(root/'policies.csv').set_index('policy')
t=pd.read_csv(root/'threshold_frontier.csv').set_index('tp')
navy='#172e49'; teal='#00766c'; purple='#76489c'; mid='#536881'
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','text.color':navy,'axes.labelcolor':mid,'xtick.color':mid,'ytick.color':mid})
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.3),gridspec_kw={'width_ratios':[1.3,1]})
fig.subplots_adjust(left=.075,right=.97,top=.715,bottom=.235,wspace=.30)
fig.text(.04,.905,'Four examples did not improve cascade Macro-F1 at any tested budget',size=16.5,weight='bold')
fig.text(.04,.835,'CCC validation   /   1,950 comments   /   22 toxic labels   /   Toxic-BERT with DeepSeek V2, reasoning off   /   Seed 42',size=10.5,color=mid)
for x in (ax,bx):
 x.spines[:].set_visible(False);x.tick_params(length=0,pad=6);x.set_axisbelow(True)
ax.grid(axis='y',color='#dfe6eb',lw=.8)
ax.set_title('A    Macro-F1 by routing budget',loc='left',fontsize=12,weight='bold',pad=14)
ax.set_ylim(.535,.631);ax.set_yticks([.54,.56,.58,.60,.62])
ax.axhline(a.loc['bert','macro_f1'],color=mid,ls='--',lw=1.3)
ax.text(29.9,.6068,'Toxic-BERT alone (0.50 cutoff)',ha='right',size=9,color=mid)
budgets=[1,2,5,10,20,30]
for arm,c,s,label in [('zero_shot',teal,'o','Zero-shot'),('four_shot',purple,'s','4-shot')]:
 v=a.loc[[f'{arm}_{k}pct' for k in budgets]].macro_f1
 ax.plot(budgets,v,color=c,marker=s,lw=2,ms=5,label=label)
ax.legend(frameon=False,loc='lower left',fontsize=10)
ax.set_xticks([1,2,5,10,20,30]);ax.set_xlim(0,31)
ax.set_xlabel('Lowest-confidence comments routed (%)',labelpad=10)
bx.set_title('B    False positives at equal recall',loc='left',fontsize=12,weight='bold',pad=14)
pol=['zero_shot_2pct','four_shot_2pct']
assert (a.loc[pol].tp==14).all()
for i,(lab,num,col) in enumerate(zip(['Zero-shot, 2% routed','4-shot, 2% routed','Threshold only, matched recall'],[*a.loc[pol].fp,t.loc[14,'fp']],[teal,purple,mid])):
 bx.barh(2-i,num,height=.42,color=col)
 bx.text(0,2-i+.33,lab,size=10);bx.text(num+2,2-i,str(num),va='center',color=col,weight='bold',size=11)
bx.set(xlim=(0,95),ylim=(-.48,2.73),xticks=[],yticks=[])
bx.set_xlabel('All three detect 14 of 22 toxic comments (63.6%).',labelpad=10,fontsize=10)
fig.text(.04,.057,'Both cascades route the same comments. The matched threshold was selected retrospectively on validation. Results are exploratory.',color=mid,size=10)
for ext in ('png','svg'):fig.savefig(root/f'CCC_4shot_routing.{ext}',dpi=195)
