#!/usr/bin/env python3
"""Select reproducible cellular H&E fields; no tumor classifier or model weights."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import json,math,hashlib
import numpy as np
import cv2,openslide
from PIL import Image,ImageDraw
from common import ROOT,read,write,dump

def features(image):
    rgb=np.asarray(image).astype(float);gray=rgb.mean(2);mx=rgb.max(2);sat=(mx-rgb.min(2))/np.maximum(mx,1)
    tissue=(gray<235)&(sat>.06)&(gray>20)
    nuclei=(rgb[:,:,2]>.96*rgb[:,:,0])&(rgb[:,:,1]<.85*rgb[:,:,0])&(gray<170)&tissue
    dark=(gray<45).mean()
    sharp=float(cv2.Laplacian(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY),cv2.CV_64F).var())
    hist=np.histogram(gray,bins=24,range=(0,256))[0].astype(float);hist/=hist.sum();entropy=-np.sum(hist[hist>0]*np.log(hist[hist>0]))
    return np.r_[rgb.mean((0,1)),rgb.std((0,1)),tissue.mean(),nuclei.mean(),dark,np.log1p(sharp),entropy],dict(tissue_fraction=float(tissue.mean()),nuclear_color_fraction=float(nuclei.mean()),dark_fraction=float(dark),sharpness=sharp)

def main():
    cases=read(ROOT/'source_data/cases.tsv');slides=read(ROOT/'source_data/case_slide_pairs.tsv');selected=[];candidate_records=[]
    for case in cases:
        options=[]
        for row in [r for r in slides if r['sample']==case['sample']]:
            sid=row['slide_id'];slide=openslide.OpenSlide(row['image']);width,height=slide.dimensions;mpp=float(row['source_mpp'])
            span=int(round(600/mpp));thumb=slide.get_thumbnail((1800,1800)).convert('RGB');tw,th=thumb.size
            rgb=np.asarray(thumb).astype(float);gray=rgb.mean(2);mx=rgb.max(2);sat=(mx-rgb.min(2))/np.maximum(mx,1)
            tissue=(gray<235)&(sat>.06)&(gray>20)
            integ=np.pad(tissue.astype(np.int32),((1,0),(1,0))).cumsum(0).cumsum(1)
            xx,yy=np.meshgrid(np.arange(0,width-span+1,span),np.arange(0,height-span+1,span));xx=xx.ravel();yy=yy.ravel()
            x0=np.floor(xx*tw/width).astype(int);y0=np.floor(yy*th/height).astype(int)
            x1=np.maximum(x0+1,np.ceil((xx+span)*tw/width).astype(int));y1=np.maximum(y0+1,np.ceil((yy+span)*th/height).astype(int))
            fraction=(integ[y1,x1]-integ[y0,x1]-integ[y1,x0]+integ[y0,x0])/((x1-x0)*(y1-y0))
            eligible=np.flatnonzero(fraction>=.80)
            if len(eligible)<12:eligible=np.flatnonzero(fraction>=.60)
            if not len(eligible):raise ValueError('No tissue fields: '+sid)
            seed=int(hashlib.sha256(('Figure3-collage:'+sid).encode()).hexdigest()[:8],16)
            chosen=np.random.default_rng(seed).choice(eligible,min(48,len(eligible)),replace=False)
            level=slide.get_best_level_for_downsample(4);down=slide.level_downsamples[level];size=int(round(span/down))
            for idx in chosen:
                x,y=int(xx[idx]),int(yy[idx]);im=slide.read_region((x,y),level,(size,size)).convert('RGB').resize((512,512),Image.Resampling.BILINEAR)
                vector,quality=features(im)
                options.append(dict(sample=case['sample'],slide_id=sid,image=row['image'],x=x,y=y,span=span,mpp=mpp,width=width,height=height,
                                    vector=vector,**quality))
            slide.close()
        eligible=[o for o in options if o['tissue_fraction']>=.75 and o['nuclear_color_fraction']>=.08 and o['dark_fraction']<.12 and o['sharpness']>=15]
        relaxed=False
        if len(eligible)<4:
            eligible=[o for o in options if o['tissue_fraction']>=.60 and o['dark_fraction']<.20];relaxed=True
        if not eligible:raise ValueError('No inspectable H&E field for '+case['sample'])
        cutoff=np.median([o['nuclear_color_fraction'] for o in eligible])
        cellular=[o for o in eligible if o['nuclear_color_fraction']>=cutoff]
        x=np.array([o['vector'] for o in cellular]);median=np.median(x,0);scale=np.maximum(np.percentile(x,75,axis=0)-np.percentile(x,25,axis=0),.01)
        distances=np.sum(((x-median)/scale)**2,1);best=cellular[int(np.argmin(distances))]
        slide=openslide.OpenSlide(best['image']);span=best['span']
        context=slide.read_region((best['x'],best['y']),0,(span,span)).convert('RGB').resize((1024,1024),Image.Resampling.LANCZOS)
        detail_span=int(round(150/best['mpp']));dx=best['x']+(span-detail_span)//2;dy=best['y']+(span-detail_span)//2
        detail=slide.read_region((dx,dy),0,(detail_span,detail_span)).convert('RGB')
        context.save(ROOT/'histology'/f'{case["sample"]}_context.png');detail.save(ROOT/'histology'/f'{case["sample"]}_detail.png')
        overview=slide.get_thumbnail((1500,1500)).convert('RGB');ow,oh=overview.size;draw=ImageDraw.Draw(overview)
        draw.rectangle((best['x']*ow/best['width'],best['y']*oh/best['height'],(best['x']+span)*ow/best['width'],(best['y']+span)*oh/best['height']),outline='#e53835',width=4)
        overview.save(ROOT/'histology'/f'{case["sample"]}_field_location.png');slide.close()
        selected.append(dict(sample=case['sample'],case_code=case['case_code'],slide_id=best['slide_id'],image=best['image'],
            x=best['x'],y=best['y'],source_span_px=span,field_um=span*best['mpp'],source_mpp=best['mpp'],
            detail_x=dx,detail_y=dy,detail_span_px=detail_span,detail_field_um=detail_span*best['mpp'],
            tissue_fraction=best['tissue_fraction'],nuclear_color_fraction=best['nuclear_color_fraction'],dark_fraction=best['dark_fraction'],sharpness=best['sharpness'],
            sampled_candidates=len(options),eligible_candidates=len(eligible),relaxed_quality_gate=int(relaxed),
            selection='cellular quality-passing field closest to the robust feature median',pathologist_roi_validation='not_available'))
        for o in options:
            candidate_records.append({k:v for k,v in o.items() if k not in ['vector','image','width','height']})
        print(case['sample'],best['slide_id'],'field',best['x'],best['y'],'tissue',round(best['tissue_fraction'],3),'nuclear-color',round(best['nuclear_color_fraction'],3),flush=True)
    write('source_data/representative_fields.tsv',selected);write('source_data/field_candidates.tsv',candidate_records)
    dump('provenance/histology.json',dict(n_cases=len(selected),n_source_sections=len(slides),field_um=600,detail_um=150,
        selection='Up to 48 deterministic tissue-grid candidates per retained section; quality gates followed by the field closest to the robust feature median of the more cellular half. No diagnostic label or genotype guides field selection.',
        pathology_labels='From original reports; representative fields are not pathologist-validated tumor ROIs.',
        image_processing='Raw H&E colors retained; resizing for display only. No generative images, stain normalization or tumor segmentation.',
        outputs='One context field, one central detail and one field-location overview for each case.'))
if __name__=='__main__':main()
