from pathlib import Path
import os,json,subprocess,shutil
R=Path(__file__).resolve().parents[2]
F=Path(os.environ['TOPIC1_FIGURE_OUTPUT']).resolve(); F.mkdir(parents=True,exist_ok=True)
S=F
os.environ.setdefault('MPLCONFIGDIR',str(F.parent/'plotting_cache'))
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.lines import Line2D
from pypdf import PdfReader,PdfWriter,Transformation
plt.rcParams.update({'font.family':'Arial','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#73818D','text.color':'#27323C','axes.labelcolor':'#27323C','xtick.color':'#455563','ytick.color':'#455563','savefig.facecolor':'white'})
STYLE=[('#24587B','-'),('#A4584A',(0,(4,1.5))),('#527969',(0,(1,1.1))),('#6F64A0',(0,(4,1.2,1,1.2))),('#887344',(0,(6,1.4,1,1.4,1,1.4)))]
def export(fig,name):
 fig.savefig(S/(name+'.pdf'))
 fig.savefig(F/(name+'.svg'))
 fig.savefig(F/(name+'.png'),dpi=150)
 plt.close(fig)
def panel_canvas(w,h):
 fig=plt.figure(figsize=(w/72,h/72));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,w),ylim=(h,0));ax.axis('off');return fig,ax
BLUE='#2D70B1';PURPLE='#A34B85';TEAL='#218B83'
def box(ax,x,y,w,h,text,color=BLUE,size=18,weight='normal',fill='white'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=7',ec=color,fc=fill,lw=1.5))
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,fontweight=weight,linespacing=1.25,color='black')
def arrow(ax,points,color=BLUE):
 for a,b in zip(points[:-2],points[1:-1]):ax.plot([a[0],b[0]],[a[1],b[1]],c=color,lw=1.4)
 ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=14,color=color,lw=1.4,shrinkA=0,shrinkB=0))
def compose_vertical(original,panel,output,gap=12):
 orig=PdfReader(original).pages[0];add=PdfReader(panel).pages[0];w=float(orig.mediabox.width);oh=float(orig.mediabox.height);ah=float(add.mediabox.height);aw=float(add.mediabox.width);assert abs(w-aw)<.01
 wr=PdfWriter();page=wr.add_blank_page(w,oh+gap+ah)
 page.merge_transformed_page(orig,Transformation().translate(0,ah+gap))
 page.merge_page(add);wr.write(output)
def render(name):
 if not shutil.which('pdftoppm'): return
 subprocess.run(['pdftoppm','-singlefile','-scale-to','1700','-png',str(S/(name+'.pdf')),str(F/name)],check=True,capture_output=True)
