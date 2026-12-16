from pathlib import Path
import sys,pickle,json,warnings
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'raw_data/MEnet/source'))
import torch,numpy as np,sklearn,pandas as pd
import importlib.util
spec=importlib.util.spec_from_file_location('menet_published_models',ROOT/'raw_data/MEnet/source/MEnet/models.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);MEnet=module.MEnet
print('Versions',torch.__version__,np.__version__,pd.__version__,sklearn.__version__,flush=True)
params=pd.read_pickle(ROOT/'raw_data/MEnet/1927.pickle')
print('Top-level',type(params),len(params),flush=True)
print('Architecture',params[0],flush=True)
print('Features',len(params[2]),list(params[2])[:4],flush=True)
print('Labels',params[3],flush=True)
print('Categories',params[5].to_string(index=False),flush=True)
print('Ensemble',len(params[1]),'imputers',len(params[4]),flush=True)
info=dict(architecture=params[0],features=len(params[2]),cell_labels=list(params[3]),folds=len(params[1]),
  categories=params[5].to_dict(orient='records'),versions=dict(torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__))
for i,imp in enumerate(params[4]):
 print('Imputer',i,imp.__dict__.keys(),'statistics',imp.statistics_.shape,'missing statistics',int(np.isnan(imp.statistics_).sum()),flush=True)
model=MEnet(*params[0]);model.load_state_dict(params[1][0]);model.eval()
with torch.no_grad():pred=torch.softmax(model(torch.tensor(params[4][0].statistics_[None,:],dtype=torch.float32)),1).numpy()
print('Null-input top',[(params[3][i],round(float(pred[0,i]),4)) for i in np.argsort(pred[0])[-5:][::-1]],flush=True)
(ROOT/'inputs/menet_model_manifest.json').write_text(json.dumps(info,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n')
(ROOT/'inputs/menet_feature_order.txt').write_text('\n'.join(params[2])+'\n')
params[5].to_csv(ROOT/'inputs/menet_categories.tsv',sep='\t',index=False)
np.savez_compressed(ROOT/'inputs/menet_imputation.npz',statistics=np.stack([imp.statistics_ for imp in params[4]]),features=np.array(params[2]),cell_labels=np.array(params[3]))
print('Manifest saved',flush=True)
