"""Create an image-disjoint cytomorphology benchmark from the public Munich smears.

Source: Matek et al., TCIA AXH3-T579, via andrewmvd/bone-marrow-cell-classification.
The mirror has no patient IDs. These partitions evaluate reference images only.
"""
from pathlib import Path
from collections import defaultdict
import hashlib
import os
from zipfile import ZipFile
import numpy as np
import pandas as pd
import cv2

BASE = Path(__file__).resolve().parents[1]
REF = BASE / "reference"
RES = BASE / "results"
FILE = Path(os.environ.get("MARROW_REFERENCE", "LocalDisk84a6b3205c64d291/bone_marrow_cell_classification_kaggle/archive.zip"))
GROUPS = {
    "Erythroid": ["EBO","PEB"],
    "Blast": ["BLA"],
    "Monocyte": ["MON"],
    "Immature granulocyte": ["MYB","PMO","MMZ"],
    "Granulocyte": ["NGB","NGS","EOS","BAS"],
    "Lymphocyte": ["LYT","LYI"],
    "Plasma cell": ["PLM"],
    "Other / artifact": ["OTH","NIF","ART","KSC","HAC","FGC","ABE"]
}
SPLITS = ["fit","tune","calibration","test"]
SEED = 180217
SIZE = 128
cv2.setNumThreads(1)


def grayscale(rgb):
    # Both preparations absorb strongly in the green channel. Suppress hue and
    # balance local contrast without using a cohort-wide normalizer.
    a = cv2.resize(rgb[:, :, 1],(SIZE,SIZE),interpolation=cv2.INTER_AREA)
    h = np.bincount(a.ravel(),minlength=256).cumsum()
    lo, hi = np.searchsorted(h, [a.size*.005,a.size*.96])
    return np.uint8(np.clip((a.astype(np.float32)-lo) * (255 / max(hi-lo,1)), 0,255))


def sample(z):
    files = defaultdict(list)
    for path in z.namelist():
        if path.lower().endswith(".jpg"):
            code = Path(path).stem.split("_")[0]
            files[code].append(path)
    assert set(files)=={c for codes in GROUPS.values() for c in codes}
    rng = np.random.default_rng(SEED)
    # Separate nearby accession numbers in blocks rather than scattering a run
    # across every partition. Filenames still cannot identify the source patient.
    selected = {}
    for cls,(name,codes) in enumerate(GROUPS.items()):
        queue = {}
        for code in codes:
            byblock = defaultdict(list)
            for f in files[code]:
                byblock[(int(Path(f).stem.split("_")[-1])-1)//100].append(f)
            order = rng.permutation(sorted(byblock))
            chunks = np.array_split(order,10)
            q=[]
            for k,blocks in enumerate(chunks):
                part = 0 if k < 7 else k-6
                q.extend((p,SPLITS[part]) for n in blocks for p in byblock[n])
            rng.shuffle(q)
            queue[code]=q
        # Sample the fine labels within each group evenly until each is exhausted.
        for _ in range(4800):
            codes_left = [k for k in codes if queue[k]]
            if not codes_left:
                break
            code=codes_left[_%len(codes_left)]
            p,part=queue[code].pop()
            selected[p]=(cls,name,code,part)
    return selected


def main():
    REF.mkdir(exist_ok=True)
    rows=[]
    seen=set()
    with ZipFile(FILE) as z:
        selected=sample(z)
        pixels=np.empty((len(selected),SIZE,SIZE),dtype=np.uint8)
        for file in z.namelist():
            if file not in selected:
                continue
            cls,group,code,part=selected[file]
            data=z.read(file)
            rgb=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            assert rgb.shape==(250,250,3)
            image=grayscale(rgb)
            digest=hashlib.sha256(image).hexdigest()
            # Quantized thumbnail keys also catch trivial JPEG recompressions.
            thumb=cv2.resize(image,(15,15),interpolation=cv2.INTER_AREA)//16
            key=thumb.tobytes()
            if key in seen:
                continue
            seen.add(key)
            pixels[len(rows)]=image
            rows.append([Path(file).stem,part,cls,group,code,digest])
            if len(rows)%5000==0:print(len(rows),flush=True)
    df=pd.DataFrame(rows,columns=["crop","split","category","group","label","sha256"])
    assert df.sha256.is_unique and df.crop.is_unique
    counts=pd.crosstab(df.group,df.split)[SPLITS]
    print(counts,flush=True)
    assert counts.min().min()>100
    df.to_csv(REF/"labels.tsv",sep="\t",index=False)
    counts.to_csv(RES/"partitions.tsv",sep="\t")
    np.save(REF/"crops.npy",pixels[:len(rows)])


if __name__=="__main__":
    main()
