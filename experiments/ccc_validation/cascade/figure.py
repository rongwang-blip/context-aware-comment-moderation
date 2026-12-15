from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
root=Path(__file__).resolve().parent
d=pd.read_csv(root/'policies.csv').set_index('policy')
fig,axs=plt.subplots(1,2,figsize=(11,4.6))
fig.subplots_adjust(left=.08,right=.97,top=.74,bottom=.23,wspace=.23)
navy='#162d49';green='#00796f';red='#ad4d20'
fig.text(.04,.90,'Small routing budgets help modestly on CCC validation',fontsize=17,weight='bold',color=navy)
fig.text(.04,.82,'1,950 comments   /   22 toxic labels   /   Lowest Toxic-BERT confidence first   /   DeepSeek V2 OFF',fontsize=11,color=navy)
x=[0,2,5,10,20,30]
a=d.loc[['threshold_50']+['route_'+str(i) for i in x[1:]]]
for ax in axs:
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6,colors=navy);ax.set_xticks(x)
 ax.set_xlabel('Comments sent to DeepSeek (%)',color=navy,labelpad=8)
 ax.grid(axis='y',color='#e1e8ec');ax.set_axisbelow(True)
ax=axs[0];ax.set_ylabel('Macro-F1',color=navy);ax.set_ylim(.54,.669)
ax.axhline(d.loc['threshold_65','macro_f1'],ls='--',color=navy)
ax.text(1,.652,'Toxic-BERT alone, threshold 0.65',fontsize=10,color=navy)
ax.plot(x,a.macro_f1,'o-',color=green,lw=2.4)
ax.text(1,.627,'0.619',color=green);ax.text(26,.563,'0.555',color=green)
ax=axs[1];ax.set_ylabel('Cumulative comments',color=navy)
for col,key,label in [(green,'fixed','Errors corrected'),(red,'broken','New errors')]:
 ax.plot(x,a[key],'o-',label=label,color=col,lw=2.4)
ax.legend(frameon=False,loc='upper left')
fig.text(.04,.028,'Offline replay at a 0.50 classification threshold. The 0.65 comparison was selected on validation. Results are exploratory.',fontsize=9,color=navy)
fig.savefig(root/'routing.png',dpi=190)
