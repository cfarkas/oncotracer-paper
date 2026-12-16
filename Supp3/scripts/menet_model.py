"""Published MEnet architecture, six weight sets and trained imputation statistics.

Pandas' compatibility loader reads the 2021-era index serialization. We consume
only the fitted finite imputation statistics, avoiding newer sklearn estimator
behavior. Filling NaNs with those statistics reproduces the published transform.
"""
import importlib.util,warnings
import numpy as np,pandas as pd,torch
from support import ROOT
class Ensemble:
 def __init__(self,device=None):
  torch.set_num_threads(4)
  torch.backends.cuda.matmul.allow_tf32=False
  torch.backends.cudnn.allow_tf32=False
  self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
  self.params=pd.read_pickle(ROOT/'raw_data/MEnet/1927.pickle')
  spec=importlib.util.spec_from_file_location('menet_published_models',ROOT/'raw_data/MEnet/source/MEnet/models.py')
  mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);self.model_class=mod.MEnet
  self.features=list(self.params[2]);self.labels=list(self.params[3]);self.categories=self.params[5]
  self.statistics=np.stack([i.statistics_ for i in self.params[4]])
  assert self.statistics.shape==(6,len(self.features)) and np.isfinite(self.statistics).all()
  assert all(not i.add_indicator and np.isnan(i.missing_values) for i in self.params[4])
  self.model=mod.MEnet(*self.params[0]).to(self.device)
 def predict(self,X,fill_offset=0.,batch_size=128):
  X=np.asarray(X,dtype=np.float32);assert X.ndim==2 and X.shape[1]==len(self.features)
  result=np.empty((6,len(X),len(self.labels)),dtype=np.float32)
  with torch.inference_mode():
   for fold,states in enumerate(self.params[1]):
    self.model.load_state_dict(states);self.model.eval()
    stats=np.clip(self.statistics[fold]+fill_offset,0,1)
    for start in range(0,len(X),batch_size):
     x=X[start:start+batch_size];filled=np.where(np.isnan(x),stats,x).astype(np.float32)
     p=torch.softmax(self.model(torch.from_numpy(filled).to(self.device)),dim=1)
     result[fold,start:start+len(x)]=p.cpu().numpy()
  assert np.isfinite(result).all() and np.allclose(result.sum(axis=2),1,atol=2e-6)
  return result.mean(axis=0),result
 def cpu_parity(self,X):
  x=np.asarray(X,dtype=np.float32);out=[]
  with torch.inference_mode():
   for i,states in enumerate(self.params[1]):
    model=self.model_class(*self.params[0]).cpu();model.load_state_dict(states);model.eval()
    filled=np.where(np.isnan(x),self.statistics[i],x)
    out.append(torch.softmax(model(torch.FloatTensor(filled)),dim=1).numpy())
  reference=np.stack(out).mean(axis=0)
  actual,_=self.predict(x)
  return float(np.max(abs(reference-actual)))
