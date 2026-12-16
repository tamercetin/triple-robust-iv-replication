"""Shared grayscale publication style and immutable data access."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
DATA=ROOT/'data'
ORDER=['B0','B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
METHODS=['joint','sequential']
BLACK='#171717'; GRAY='#707070'; LIGHT='#d8d8d8'
STYLE={'joint':dict(color=BLACK,marker='o',mfc=BLACK,mec=BLACK),
       'sequential':dict(color=GRAY,marker='s',mfc='white',mec=GRAY)}
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],
 'mathtext.fontset':'stix','font.size':10,'axes.titlesize':11,
 'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
 'legend.fontsize':9,'axes.linewidth':.65,'lines.linewidth':1.35,
 'lines.markersize':4,'xtick.major.width':.6,'ytick.major.width':.6,
 'xtick.minor.width':.4,'ytick.minor.width':.4,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
 'text.color':BLACK,'axes.labelcolor':BLACK,'xtick.color':BLACK,'ytick.color':BLACK})

def load():
    return (pd.read_csv(DATA/'summary.csv'),
            pd.read_csv(DATA/'replications.csv.gz',low_memory=False),
            pd.read_csv(DATA/'paired_comparisons.csv'))

def clean(ax,grid='y'):
    for side in ['top','right']:ax.spines[side].set_visible(False)
    for side in ['bottom','left']:ax.spines[side].set_color('#777777')
    ax.set_axisbelow(True)
    ax.grid(axis=grid,color='#e5e5e5',lw=.5)
    ax.tick_params(which='major',length=3,pad=3)

def label(ax,letter,title):
    ax.set_title(f'{letter}  {title}',loc='left',pad=10)

def human(x,pos=None):
    if abs(x)>=1e6:return f'{x/1e6:g}m'
    if abs(x)>=1e3:return f'{x/1e3:g}k'
    return f'{x:g}'

def save(fig,name):
    # Preserve a consistent canvas; reserve margins explicitly in each figure.
    # Publish each export only after its complete bytes have been written.
    for fmt in ['pdf','svg','png']:
        temporary=FIG/f'{name}.tmp.{fmt}'
        fig.savefig(temporary,format=fmt,**({'dpi':450} if fmt=='png' else {}))
        temporary.replace(FIG/f'{name}.{fmt}')
    plt.close(fig)
