"""Direct vector output and white-background review copies."""
from archive_cohorts import E, CACHE, pd, np, ROOT
from matplotlib import pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.unicode_minus':True,'ps.fonttype':42,
                     'pdf.fonttype':42, 'axes.linewidth':.7})
BLUE, ORANGE, DARK, LIGHT = '#015a83', '#aa3e0c', '#192b3a','#d7dfe3'
figdir=ROOT/'figures'/'mobility'


def save(fig,stem):
    for fmt in ['pdf','eps','jpg']:
        fig.savefig(figdir/(stem+'.'+fmt),dpi=600,facecolor='white',
                    **({'pil_kwargs':{'quality':97,'subsampling':0}} if fmt=='jpg' else {}))
    plt.close(fig)


def run():
    figdir.mkdir(parents=True,exist_ok=True)
    t=pd.read_csv(E/'cohorts.csv')
    c=pd.read_csv(CACHE/'curves.csv')
    f=c.query('design=="archive" and fold==2016 and budget<=14')
    a=f.query('scenario=="zero"')
    b=f.query('scenario=="one"')
    fig,ax=plt.subplots(figsize=(7.1,3.8))
    fig.subplots_adjust(left=.115,right=.966,top=.81,bottom=.165)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=LIGHT,lw=.6)
    ax.plot(b.budget,b.advantage*100,'s-',lw=1.6,color=ORANGE,ms=5,label='One correction')
    ax.plot(a.budget,a.score_path*100,'^:',lw=1.8,color=DARK,ms=6,label='Forest order')
    ax.plot(a.budget,a.advantage*100,'o--',lw=1.4,color=BLUE,ms=4.5,mfc='white',label='Recorded optimum')
    ax.axhline(-2,color='#666666',lw=.8,ls='--')
    ax.text(13.9,-1.92,'2-point tolerance',color='#505050',ha='right',va='bottom',fontsize=9)
    ax.set_xticks(range(15))
    ax.set_xlim(-.35,14.4)
    ax.set_ylim(-3.23,.25)
    ax.set_xlabel('Permitted transfers between programmes')
    ax.set_ylabel('Gap to reference (pp)')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.005),ncol=3,frameon=False,columnspacing=1.15,
              handletextpad=.4,fontsize=9.6)
    save(fig,'Fig1')
    s=pd.read_csv(E/'ties.csv')
    fig,axs=plt.subplots(1,2,figsize=(7.1,4.05),sharey=True)
    fig.subplots_adjust(left=.10,right=.965,top=.827,bottom=.235,wspace=.10)
    for ax,tag,name in zip(axs,['archive','noSB'],['All programmes','Without SBIR/STTR']):
        a=t[(t.design==tag)&(t.q==20)].sort_values('fold')
        quant=s[s.design==tag].pivot(index='year',columns='quantile',values='one')
        y=np.arange(9)
        ax.set_title(name,fontsize=10.4)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.55,color=LIGHT)
        ax.hlines(y-.15,quant[.05],quant[.95],color='#647684',lw=2.2,label='Random ties: 5th–95th')
        ax.plot(quant[.05],y-.15,'|',ms=6,color='#647684')
        ax.plot(quant[.95],y-.15,'|',ms=6,color='#647684')
        ax.plot(a.one,y-.15,'s',ms=5,color=ORANGE,label='Exact match')
        ax.plot(a.one_slack,y+.15,'o',ms=5,color=BLUE,mfc='white',mew=1.5,label='2-point tolerance')
        ax.set_yticks(y,a.fold)
        ax.set_ylim(8.55,-.55)
        ax.set_xticks(range(0,34,5) if tag=='archive' else range(0,76,15))
        ax.set_xlim((-1.5,34) if tag=='archive' else (-3.5,79))
    fig.text(.53,.109,'Minimum transfers with one possible correction',ha='center')
    h,l=axs[0].get_legend_handles_labels()
    fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=9.5,columnspacing=1.15,handletextpad=.35)
    save(fig,'Fig2')


if __name__=='__main__':
    run()
