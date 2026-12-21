"""Create an internal validation report and an independently blinded review sheet."""
from io import BytesIO
from pathlib import Path
import json
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import xlsxwriter
from reference import BASE, RES, GROUPS, SEED
from transfer import raw as load

OUT=BASE/"review"
INDIGO="#243c5e"
TEAL="#006f71"
RED="#9e4028"
INK="#132531"
GRAY="#4a5a66"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"text.color":INK,
                     "xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42})
STEM="LocalStudy6f449086d666035d"


def patch(row,width=270):
    im=Image.fromarray(load(row.field))
    # Position the candidate at the center without changing the input color levels.
    half=width//2
    x,y=row.x,row.y
    img=Image.new("RGB",(width,width),"white")
    img.paste(im,(half-x,half-y))
    return img


def review(d):
    book=OUT/(STEM+"_HE_blind_review.xlsx")
    if book.exists():
        # Keep every existing workbook, including any notes and formatting from a reviewer.
        print("Retained existing blinded review workbook:", book.name)
        return
    wb=xlsxwriter.Workbook(book)
    tab=wb.add_worksheet("Revisión")
    tab.freeze_panes(4,1)
    tab.hide_gridlines(2)
    tab.set_zoom(90)
    def fmt(**kw):
        return wb.add_format({"font_name":"Calibri","font_size":12,"valign":"vcenter",
                              "font_color":INK,**kw})
    head=fmt(bg_color=INDIGO,bold=True,font_color="white",font_size=16)
    note=fmt(text_wrap=True,bg_color="#eef4f6")
    col=fmt(bg_color=TEAL,bold=True,font_color="white")
    tab.merge_range("A1:F1","  LocalStudy6f449086d666035d    Cultivo de médula ósea   /   Hematoxilina y eosina   /   100×",head)
    tab.set_row(0,34)
    tab.merge_range("A2:F2","  Revise el objeto central de cada recorte. Elija la morfología más probable y la confianza. Use «Indeterminado» ante duda de linaje.",note)
    tab.merge_range("A3:F3","  Cada fila corresponde a una detección. Marque detritos, células superpuestas o imágenes insuficientes en la primera lista. La planilla no contiene predicciones.",note)
    tab.set_row(1,28);tab.set_row(2,28);tab.set_row(3,24)
    for i,(name,width) in enumerate(zip(["Código","Campo","Recorte de H&E","Morfología","Confianza","Observaciones"],[14,11,29,34,17,54])):
        tab.set_column(i,i,width)
        tab.write(3,i,name,col)
    morph=["Precursor eritroide","Blasto sin linaje definido","Monoblasto o promonocito","Monocito maduro","Precursor granulocítico","Granulocito maduro","Linfocito","Plasmocito","Otra célula","Indeterminado","Artefacto o detrito","Superposición","Imagen insuficiente"]
    tab.data_validation(4,3,len(d)+3,3,{"validate":"list","source":morph})
    tab.data_validation(4,4,len(d)+3,4,{"validate":"list","source":["Alta","Media","Baja"]})
    tab.autofilter(3,0,len(d)+3,5)
    formats=[fmt(bg_color=c,text_wrap=True,bottom=1,bottom_color="#c0ced0") for c in ("#ffffff","#f1f6f7")]
    for i,row in enumerate(d.sample(frac=1,random_state=SEED).itertuples(),4):
        style=formats[i%2]
        tab.set_row(i,147)
        tab.write(i,0,row.id,style);tab.write(i,1,str(row.field)+".tif",style)
        for c in range(2,6):tab.write_blank(i,c,None,style)
        buf=BytesIO()
        patch(row).save(buf,format="PNG")
        tab.insert_image(i,2,row.id+".png",dict(image_data=buf,x_scale=.69,y_scale=.69,
                     x_offset=6,y_offset=4,object_position=1,description="Campo "+str(row.field)))
    tab.set_landscape();tab.fit_to_pages(1,0);tab.repeat_rows(0,3)
    wb.close()


def title(fig,n,heading,sub):
    fig.text(.055,.958,"LocalStudy6f449086d666035d   /   CULTURED MARROW CELLS",weight="bold",color=TEAL,size=9)
    fig.text(.945,.958,f"{n}   /   2",ha="right",color=GRAY)
    fig.text(.055,.91,heading,fontsize=17,weight="bold")
    fig.text(.055,.88,sub,fontsize=10,color=GRAY)


def write_report(d):
    primary=json.loads((RES/"transfer.json").read_text())
    shape=json.loads((RES/"shape_transfer.json").read_text())
    joined=d.merge(pd.read_table(RES/"shape_candidates.tsv")[["id","review_hint"]],on="id",suffixes=("","_shape"))
    joint=joined.review_hint.ne("Unresolved") & (joined.review_hint==joined.review_hint_shape)
    assert not joint.any() and joined.id.is_unique and len(joined) == len(d)
    metrics=pd.read_table(RES/"reference_metrics.tsv",index_col=0)
    outlines=pd.read_table(RES/"shape_metrics.tsv",index_col=0)
    ntest=int(metrics.loc["macro avg","support"])
    assert ntest==primary["reference_image_test_n"]
    assert int(outlines.loc["macro avg","support"])==shape["test_count"]
    stats=pd.read_table(RES/"objects.tsv")
    counts=stats.reason.value_counts()
    fields=len(json.loads((BASE.parent/"raw_data_microscopy"/STEM/"he_manifest.json").read_text()))
    assert len(d)==counts.retained==primary["culture_objects"]
    net=(joined.review_hint!="Unresolved").sum()
    contour=(joined.review_hint_shape!="Unresolved").sum()
    assert net==0 and contour==2, "Review the interpretation if the result changes"
    figfile=OUT/(STEM+"_HE_model_review.pdf")
    with PdfPages(figfile,metadata={"Title":"LocalStudy6f449086d666035d  |  H&E cell morphology"}) as pdf:
        f=plt.figure(figsize=(8.5,11))
        title(f,1,"Cell morphology in the LocalStudy6f449086d666035d culture",f"Neither model could establish cell lineage in the {len(d)} objects retained for review.")
        names=["Erythroid","Blast","Monocyte","Immature gran.","Granulocyte","Lymphocyte","Plasma cell","Other / artifact"]
        cm=pd.read_table(RES/"confusion.tsv",index_col=0).values
        v=cm/cm.sum(axis=1)[:,None]*100
        f.text(.055,.82,"A    Performance on held-out reference images",weight="bold",size=12)
        ax=f.add_axes([.19,.46,.43,.335])
        ax.imshow(v,cmap=LinearSegmentedColormap.from_list("cm",["#f5f8fa","#4ba7a4","#162f58"]),vmin=0,vmax=100)
        for (i,j),p in np.ndenumerate(v):
            ax.text(j,i,str(round(p)) if p>=.5 else "·",ha="center",va="center",color="white" if p>56 else INK,fontsize=9)
        ax.set_xticks(range(8),names,rotation=38,ha="right",fontsize=8)
        ax.set_yticks(range(8),names,fontsize=8)
        ax.tick_params(length=0,pad=5)
        ax.spines[:].set_visible(False)
        f.text(.65,.767,"Grayscale ResNet-18",weight="bold",size=11)
        f.text(.65,.726,f"{ntest:,} test images\n{metrics.loc['accuracy','precision']:.1%} accuracy\n{metrics.loc['macro avg','f1-score']:.3f} macro F1",va="top",linespacing=1.5,size=10)
        f.text(.65,.646,"Rows show expert labels.\nColumns show predictions.\nValues are row percentages.",va="top",linespacing=1.4)
        f.text(.65,.566,"The reference has no separate\nmonoblast class. The split is by\nimage block. Patient identities\nwere unavailable.",va="top",linespacing=1.4)
        f.text(.055,.357,"B    Transfer to cultured cells stained with H&E",weight="bold",size=12)
        vals=[["Model","Macro F1","Source AUC","Review candidates"],
              ["ResNet-18",f"{metrics.loc['macro avg','f1-score']:.3f}",f'{primary["domain_auroc"]:.3f}',f"{net} of {len(d)}"],
              ["Cell outlines",f"{outlines.loc['macro avg','f1-score']:.3f}",f'{shape["domain_auroc"]:.3f}',f"{contour} of {len(d)}"]]
        for i,line in enumerate(vals):
            for x,t in zip([.065,.315,.523,.718],line):
                f.text(x,.317-.028*i,t,weight="bold" if i==0 else "normal",color=TEAL if i==0 else INK)
        f.text(.055,.219,f"Source AUC measures how well a classifier separates the reference smears from this culture.\nA value near 1 indicates that the images differ markedly. F1 describes the reference only.\nThe outline model used {shape['test_count']:,} reference test images with complete contours.",va="top",linespacing=1.4,size=9.5)
        f.text(.055,.135,"The neural model abstained on both possible erythroid precursors. The images alone cannot\nconfirm the technician’s observations or give a reliable differential count.",va="top",linespacing=1.4,size=9.5,weight="bold")
        f.text(.055,.048,"Reference    Matek et al. 2021    ·    doi.org/10.7937/TCIA.AXH3-T579    ·    May–Grünwald–Giemsa smears",size=8,color=GRAY)
        pdf.savefig(f);plt.close(f)
        f=plt.figure(figsize=(8.5,11))
        title(f,2,"Fields for expert review","Six H&E examples at 100× and two candidates selected by the outline model alone.")
        crops=pd.read_table(BASE.parent/"source_data/marrow_he_crops.tsv").sort_values("image_order")
        assert len(crops)==6
        for i,r in enumerate(crops.itertuples()):
            ax=f.add_axes([.055+.166*(i%3),.718-.128*(i//3),.162,.125])
            ax.imshow(load(r.field)[r.top:r.top+r.height_px,r.left:r.left+r.width_px])
            ax.set_axis_off()
        f.text(.575,.795,"Acquisition and screening",size=11,weight="bold")
        f.text(.575,.759,f"{fields} original TIFF files\n{len(stats)} detected objects\n{counts.edge} near the edge\n{counts['repeat']} repeat detections\n{counts['size']} outside the size range\n{counts.retained} retained for review",va="top",linespacing=1.55,size=10)
        f.text(.055,.553,"Each crop spans 224 × 224 pixels. Magnification was reported by the investigator. No scale calibration was available.",size=8.6,color=GRAY)
        hints=joined[joined.review_hint_shape!="Unresolved"]
        assert hints.id.tolist()==["H15-01","H37-12"]
        for i,r in enumerate(hints.itertuples()):
            x=.055+.285*i
            ax=f.add_axes([x,.304,.25,.20])
            ax.imshow(patch(r,200));ax.axis("off")
            f.text(x+.125,.282,r.id,ha="center",weight="bold",size=10)
        f.text(.636,.47,"Why both are unresolved",weight="bold",size=10.5)
        f.text(.636,.433,"Neither crop consistently fell\nwithin the neural network’s\nreference range. The apparent\ncontour resemblance alone\ncannot establish erythroid\ndifferentiation.",va="top",linespacing=1.49,size=9.6)
        f.text(.055,.214,"Review criteria",weight="bold",size=12)
        f.text(.055,.183,"Each object was checked in 200, 250 and 300 pixel crops. At each scale we required one label in\nthe class-specific 90% reference prediction set, agreement with the highest score, and a distance\nto the nearest reference images below the calibration limit. The 90% level applies only to the\nreference calibration. The separate workbook hides all predictions for independent review.",va="top",linespacing=1.48,size=9.45)
        f.text(.055,.048,"Internal research review    ·    Distinct images and antibody fields cannot establish coexpression in a given cell.",size=8.4,color=GRAY)
        pdf.savefig(f);plt.close(f)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    d=pd.read_table(RES/"culture_candidates.tsv")
    write_report(d)
    review(d)
