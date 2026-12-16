"""Paper palette: independent pathology groups and native classifier class colors."""
import json,zipfile,os
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb,to_hex
from paper_data import PAPER,stamp
INK='#000000';MUTED='#777D82';BLUE='#157EA4';PURPLE='#70439A';RED='#C63948';MISSING='#E1E3E5'
PATHOLOGY_COLORS={
 'Benign cyst':'#96999B','CLL / SLL':'#345B9B','Follicular / small B-cell lymphoma':'#53821B',
 'Glioma':'#ECA42A','Hodgkin lymphoma':'#CC538B','Large B-cell lymphoma':'#198A98',
 'Mantle cell lymphoma':'#EB7947','Meningioma':'#8763AB','Unresolved pathology':'#676D75'}

def pathology_color(row):return PATHOLOGY_COLORS.get(row.get('pathology_family',''),'#676D75')
def group_color(row):
 if row.get('collection')=='FFPE':return pathology_color(row)
 if row.get('analysis_role')=='control':return '#9A9E9F'
 from model_scope import cns_context
 if cns_context(row):return '#A44994'
 if 'leukemia' in row.get('clinical_diagnosis','').lower():return '#168D8D'
 return '#5A7391'

def model_colors():
 resource_root=Path(os.environ.get('FIGURE_RESOURCE_ROOT',PAPER.parent))
 marlin=resource_root/'tools/MARLIN/MARLIN_realtime/files/marlin_v1.class_annotations.xlsx'
 sturgeon=resource_root/'resources/sturgeon_models/general.zip'
 annotations=pd.read_excel(marlin,sheet_name='AL_ref');colors={'MARLIN':{},'Sturgeon':{}}
 for r in annotations.to_dict('records'):
  for key in ['class_name_old','class_name_current']:colors['MARLIN'][str(r[key])]=r['color_mc']
 with zipfile.ZipFile(sturgeon) as z:
  colors['Sturgeon']=json.loads(z.read('colors.json'));merge=json.loads(z.read('merge.json'))
  for name,members in merge.items():
   if name not in colors['Sturgeon']:
    rgb=[to_rgb(colors['Sturgeon'][m]) for m in members if m in colors['Sturgeon']]
    if rgb:colors['Sturgeon'][name]=to_hex(np.mean(rgb,axis=0))
 return colors,[stamp(marlin),stamp(sturgeon)]
