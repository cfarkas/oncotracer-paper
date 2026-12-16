"""Render the private clinical cross-check with all original sample and cohort assignments."""
import os
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
DEST=HERE/"private"


def make_plot(auc, delta):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(11.3,6.7),gridspec_kw={"width_ratios":[.95,1.28]})
    fig.subplots_adjust(left=.105,right=.98,top=.88,bottom=.12,wspace=.64)
    a,b=axes
    order=auc.sort_values(["auc","method_acronym"],ascending=[False,True],na_position="last").reset_index(drop=True)
    for i,r in order.iterrows():
        if pd.isna(r.auc):
            a.text(.5,i,"incomplete calls",ha="center",va="center",size=7.8,color="#5d6772",bbox={"facecolor":"white","edgecolor":"none","pad":1})
        else:
            a.scatter(r.auc,i,s=32 if r.method_acronym=="ED" else 20,color="#166b63" if r.method_acronym=="ED" else "#365a74",zorder=3)
    a.set(yticks=np.arange(len(order)),yticklabels=order.method_acronym,xlim=(-.025,1.025),ylim=(len(order)-.5,-.8),
          xlabel="Area under the ROC curve")
    a.axvline(.5,color="#70777a",linestyle=":",linewidth=.9)
    a.grid(axis="x",alpha=.13)
    a.tick_params(axis="y",labelsize=8)
    for aa,key,title in ((a,"A","B-reference fraction and registered ALL"),(b,"B","Registered ALL minus control")):
        aa.set_title(title,loc="left",fontsize=11,fontweight="bold",pad=15)
        aa.text(-.065,1.092,key,transform=aa.transAxes,weight="bold",size=15)
    cols=delta.sort_values("difference_pp",ascending=False).reset_index(drop=True)
    b.axvline(0,color="#606a70",lw=.9)
    for j,row in cols.iterrows():
        color="#205783" if row.raw_p<.05 else "#717d82"
        b.plot([row.ci_low_pp,row.ci_high_pp],[j,j],lw=1.5,color=color)
        b.scatter(row.difference_pp,j,s=23,color=color,zorder=3)
    b.set(yticks=np.arange(len(cols)),yticklabels=cols.cell_type,ylim=(len(cols)-.5,-.7),xlabel="Difference in estimated DNA fraction (percentage points)")
    b.tick_params(axis="y",labelsize=8)
    b.grid(axis="x",alpha=.12)
    for ext in ("pdf","png"):
        out=DEST/("Figure4_clinical_crosscheck."+ext)
        temp=out.with_suffix(".partial")
        fig.savefig(temp,format=ext,dpi=180,bbox_inches="tight",pad_inches=.22)
        temp.chmod(0o600);temp.replace(out)
    plt.close(fig)


def main():
    os.umask(0o077)
    with sqlite3.connect(f"file:{DEST/'Figure4_clinical_validation.sqlite'}?mode=ro",uri=True) as db:
        def read(t):
            return pd.read_sql_query("select * from "+t,db)
        summary=read("summary").set_index("measure").value
        auc=read("diagnosis_benchmark")
        delta=read("figure4_contrast")
        align=read("target_alignment")
        episodes=read("hospital_episodes")
        coverage=read("model_coverage")
    make_plot(auc,delta)
    matched=align[align.same_day.eq(1)&align.same_compartment.eq(1)&align.figure4_composition.eq(1)]
    compare=auc.loc[auc.method_acronym.isin(["EB50","ED","BRM","O-NNLS","bVAE","XAttn"])].copy()
    table="\n".join(f"| {r.method_acronym} | {int(r.available)} de {int(r.cases+r.controls)} | {r.auc:.3f} | {r.raw_exact_p:.3f} |" for r in compare.itertuples())
    sig=delta[delta.raw_p<.05].sort_values("raw_p")
    cell_table="\n".join(f"| {r.cell_type} | {r.difference_pp:+.2f} | {r.ci_low_pp:+.2f} a {r.ci_high_pp:+.2f} | {r.raw_p:.5f} |" for r in sig.itertuples())
    report=f"""# Cruce clínico de la Figura 4

**Se conservan todas las muestras y las clasificaciones del estudio. LocalStudy3298ea3d4d3e2f97 sigue en el grupo LLA.** El inventario contiene {summary['Paper registry records retained']} registros de trazabilidad y {summary['Main paper library inventory retained']} bibliotecas del paper. Las {summary['Blood-model specimens including registry controls']} bibliotecas del panel de sangre y médula conservan su lugar en la base. El contraste de la Figura 4 tiene seis casos de LLA y siete controles.

## Mediciones aportadas por el hospital

El adjunto PACIENTES contiene {summary['Hospital patients']} pacientes, {len(episodes)} episodios y {summary['Hospital specimen codes']} códigos ONCO. Ocho de estos códigos corresponden a muestras con estimación hematológica en la Figura 4. El investigador ha cuestionado la atribución clínica del correo. Sus valores y comentarios se conservan con procedencia separada y verificación pendiente. La definición de los grupos procede del registro del paper.

Un código, {matched.iloc[0].specimen}, coincide en día y compartimento con un mielograma que consigna {matched.iloc[0].value:g} % de blastos. El panel de referencia estima fracciones de ADN de 17 estados normales y carece de una clase de blastos. La vinculación de ese código con el registro también requiere confirmar un segundo identificador. En el conjunto disponible no existe un diferencial contemporáneo e independientemente verificado que mida un estado normal comparable en la muestra secuenciada.

## Comparación secundaria de los modelos

Se evaluó la suma de las fracciones de ADN asignadas a linfocitos B naïve y de memoria frente a las etiquetas originales de LLA y control. Se conservaron los trece integrantes del contraste. La tabla `model_coverage` registra todas las muestras, incluso cuando un método se abstiene por cobertura. Para cada método, el AUC requiere una predicción para los trece participantes. Los métodos disponen de un estado para las 16 bibliotecas del modelo hematológico.

| Método | Predicciones | AUC | P exacta bilateral |
|---|---:|---:|---:|
{table}

El AUC expresa la capacidad del porcentaje B para ordenar estos casos y controles de acuerdo con la etiqueta del estudio. La P permuta dichas etiquetas a nivel de donante. La comparación es retrospectiva, contiene muestras de distinto origen y examina múltiples métodos. La composición celular verdadera y el desempeño diagnóstico en pacientes nuevos requieren mediciones independientes.

## Contraste de la Figura 4 con EB50

Se calcularon los 17 contrastes con el consenso EB50 de seis casos frente a siete controles con la prueba t bilateral de Student para dos muestras independientes de varianza común. La tabla muestra los resultados con P cruda inferior a 0,05. Los 17 resultados están en `figure4_contrast`.

| Estado celular | LLA menos control (pp) | IC del 95 % (pp) | P cruda |
|---|---:|---:|---:|
{cell_table}

## Pie del gráfico

**A.** Área bajo la curva ROC para la fracción conjunta de referencia B y la pertenencia al grupo LLA según el paper. El verde identifica el codificador–decodificador (ED), analizado de forma exploratoria tras revisar los diagnósticos. Una abstención conserva la muestra en el denominador e impide calcular AUC para ese método en el grupo completo. **B.** Diferencia media en fracción de ADN entre seis casos y siete controles, con intervalos de confianza del 95 %. Azul indica P cruda inferior a 0,05.
"""
    path=DEST/"clinical_crosscheck.md"
    temp=path.with_suffix(".partial");temp.write_text(report);temp.chmod(0o600);temp.replace(path)


if __name__=="__main__":
    main()

