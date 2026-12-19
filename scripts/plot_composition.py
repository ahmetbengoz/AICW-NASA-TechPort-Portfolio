"""Generate original vector figures and white-background review copies from the audit."""
from audit_shortlists import OUT, ROOT, pd, np
from matplotlib import pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.unicode_minus':True,'ps.fonttype':42,
                     'pdf.fonttype':42, 'axes.linewidth':.7})
BLUE, ORANGE, DARK = '#155683', '#b64a20', '#182330'
figdir=ROOT/'figures'/'composition'
figdir.mkdir(parents=True,exist_ok=True)


def save(fig,stem):
    for fmt in ['pdf','eps','jpg']:
        fig.savefig(figdir/(stem+'.'+fmt),dpi=600,facecolor='white',
                    **({'pil_kwargs':{'quality':97,'subsampling':0}} if fmt=='jpg' else {}))
    plt.close(fig)


def run():
    data = pd.read_csv(OUT/'folds.csv')
    sub = data.query('q==.2 and outcome=="attainment"')
    a=sub.query('design=="random"').groupby('rule').mean(numeric_only=True)
    order = ['minimal','boost','programme_mean','forest','ridge','gain','additive','waspas']
    labels=['Reduced forest','Boosting','Programme mean','Direct forest','Ridge','Estimated gain',
            'Learned sum','Learned WASPAS']
    a=a.loc[order]*100
    fig,ax=plt.subplots(figsize=(7.1,3.8))
    fig.subplots_adjust(left=.245,right=.965,top=.851,bottom=.18)
    y=np.arange(len(a))
    ax.axvline(0,color='#68727b',lw=1)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e0e5e9',lw=.8)
    for col,name,color,marker,off in [('lift','Pooled',DARK,'o',-.2),('mix','Mix',BLUE,'s',0),
                                       ('within','Within',ORANGE,'^',.2)]:
        ax.scatter(a[col],y+off,color=color,s=34,marker=marker,label=name,zorder=3)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlim(-5,16)
    ax.set_xticks(np.arange(-4,17,4))
    ax.set_xlabel('Difference in mean attainment (percentage points)')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.005),ncol=3,frameon=False,handletextpad=.4)
    save(fig,'Fig1')
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.8),gridspec_kw={'width_ratios':[5,4]},sharey=True)
    fig.subplots_adjust(left=.115,right=.98,top=.87,bottom=.21,wspace=.16)
    for ax,mode,title in zip(axs,['grouped','rolling'],['Unseen programmes','Start windows (October)']):
        p=sub.loc[sub.design.eq(mode)].pivot(index='fold',columns='rule',values='lift')*100
        x=np.arange(len(p))
        ax.set_title(title,fontsize=11)
        ax.axhline(0,color='#68727b',lw=.8)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e0e5e9',lw=.7)
        ax.plot(x,p.forest,'o',color=BLUE,ms=7,label='Direct forest')
        ax.plot(x,p.additive,'s',markerfacecolor='none',mew=1.6,color=ORANGE,ms=7.6,label='Learned sum')
        ax.vlines(x,np.minimum(p.forest,p.additive),np.maximum(p.forest,p.additive),
                  lw=1.2,color='#a3aeb8',zorder=1)
        ax.set_xticks(x,[('G'+str(i) if mode=='grouped' else str(i)) for i in p.index])
        ax.set_xlim(-.48,len(p)-.52)
        ax.set_ylim(-27,41)
    axs[0].set_ylabel('Pooled lift (percentage points)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2)
    save(fig,'Fig2')
    draws=pd.read_csv(OUT/'blocked_draws.csv')
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.35))
    fig.subplots_adjust(left=.102,right=.975,bottom=.22,top=.855,wspace=.255)
    for ax,col,title in zip(axs,['pooled','proportional'],['Pooled slots','Proportional slots']):
        v=draws[col].to_numpy()*100
        ax.hist(v[1:],bins=20,color=BLUE,edgecolor='white',linewidth=.65)
        ax.axvline(v[0],color=ORANGE,ls='--',lw=2)
        ax.set_title(title,fontsize=11)
        ax.text(.04,.94,'Observed: %.2f'%v[0],color=ORANGE,fontsize=9,va='top',
                transform=ax.transAxes,bbox={'facecolor':'white','edgecolor':'none','pad':1.5})
        ax.set_ylim(0,ax.get_ylim()[1]*1.18)
    axs[0].set_ylabel('Number of permutations')
    fig.text(.53,.048,'Attainment lift (percentage points)',ha='center')
    save(fig,'Fig3')


if __name__=='__main__':
    run()
