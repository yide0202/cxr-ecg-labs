"""Reproduce all five fixed-24-h calibration curves from supplied aggregate bins.
Run through reproduce.py to select the output directory.
Requires: numpy, pandas, matplotlib. No patient-level data or model inference.
"""
from pathlib import Path
import os
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parents[2]
F=Path(os.environ['TOPIC1_FIGURE_OUTPUT']).resolve()/'calibration'; F.mkdir(parents=True,exist_ok=True)
CODES=['001','010','100','011','101','110','111']
LABELS={'001':'Labs','010':'ECG','100':'CXR','011':'ECG + Labs','101':'CXR + Labs'}
matplotlib.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
'font.size':10,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
'figure.dpi':160,'savefig.dpi':200,'mathtext.fontset':'stix'})
bins=pd.read_csv(Path(os.environ['TOPIC1_CALIBRATION_BINS']),dtype={'mask':str})
methods=[('A','Original probabilities','#222222','o','-'),('B','Intercept recalibration','#0072B2','s','--'),('C','Two-parameter recalibration','#D55E00','^','-.')]
for seed in range(20260904,20260909):
    fig,axes=plt.subplots(2,3,figsize=(8.0,5.6),sharex=True,sharey=True)
    for i,mask in enumerate(CODES[:5]):
        ax=axes.flat[i]
        ax.plot([0,1],[0,1],color='.7',lw=.8,zorder=0)
        for method,lab,color,marker2,ls in methods:
            d=bins[(bins.seed==seed)&(bins['mask']==mask)&(bins.method==method)&(bins.admissions>0)&bins.MeanPred.notna()&bins.Mortality.notna()].sort_values('bin')
            assert len(d)>0,(seed,mask,method)
            assert np.all(np.isfinite(d[['MeanPred','Mortality']]))
            ax.plot(d.MeanPred,d.Mortality,color=color,marker=marker2,ms=3.7,lw=1.1,linestyle=ls,label=lab)
        ax.set_xlim(-.025,1.025);ax.set_ylim(-.025,1.025)
        ax.set_xticks([0,.25,.5,.75,1]);ax.set_yticks([0,.25,.5,.75,1])
        ax.tick_params(axis='both',length=3,pad=2)
        # Panel identifiers are outside the plotting area; full title remains in LaTeX.
        ax.text(.5,-.32,f'({chr(97+i)}) {LABELS[mask]}',ha='center',va='top',transform=ax.transAxes,fontsize=10)
        if i%3==0:ax.set_ylabel('Observed mortality')
        if i>=3:ax.set_xlabel('Mean predicted risk',labelpad=4)
    legax=axes.flat[5];legax.axis('off')
    handles=[Line2D([0],[0],color=c,marker=m,lw=1.1,linestyle=ls,label=lab) for _,lab,c,m,ls in methods]
    handles.append(Line2D([0],[0],color='.7',lw=.8,label='Ideal calibration'))
    legax.legend(handles=handles,loc='center',frameon=False,fontsize=8.7,handlelength=2.5,labelspacing=.9)
    fig.subplots_adjust(left=.09,right=.98,bottom=.15,top=.98,wspace=.26,hspace=.60)
    out=F/('Figure_A5_calibration.pdf' if seed==20260905 else f'calibration_{seed}.pdf');fig.savefig(out,bbox_inches='tight',pad_inches=.04)
    # PDF is the portable deliverable; no raster image is embedded.
    plt.close(fig)
