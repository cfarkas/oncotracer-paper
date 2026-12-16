"""Reader workbook for the twelve manuscript CSVs, one sheet per figure."""
import csv
from itertools import groupby
import math
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile


PAPER = Path(__file__).resolve().parents[2]
TABLES = PAPER / "Supplementary_Tables"
TARGET = PAPER / "dossiers/OncoTracer_Supplementary_Tables.xlsx"
ID_FIELDS = {"sample","library_id","donor","variant_id","chrom","gene","genes","case_code","ref","alt",
             "marker","matrix","study","clinvar_id","label","event_id","region","specimen_id","series"}


def sections(n):
    # A panel only needs the fields used for its observations. Preserve the CSV's column names.
    with (TABLES / f"Supp_Table{n}.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source)
        columns = next(rows)
        assert columns[:2] == ["source_panel", "section"]
        for (panel, key), group in groupby(rows, key=lambda row:tuple(row[:2])):
            data = list(group)
            assert all(len(r) == len(columns) for r in data)
            use = [i for i in range(2,len(columns)) if any(r[i] for r in data)]
            yield panel, key, [columns[i] for i in use], [[r[i] for i in use] for r in data]


def sheet_name(n):
    return f"Fig {n}" if n <= 6 else f"Fig S{n-6}"


def make(path):
    import xlsxwriter
    index = (TABLES/"Contents.txt").read_text().splitlines()
    with xlsxwriter.Workbook(path, {"strings_to_formulas":False,"strings_to_urls":False}) as book:
        book.set_properties({"title":"OncoTracer figure data", "author":"OncoTracer study team"})
        title = book.add_format({"font_size":14,"bold":True,"bg_color":"#143648","font_color":"white","valign":"vcenter","text_wrap":True})
        note = book.add_format({"font_size":10,"font_color":"#233c46","valign":"vcenter","text_wrap":True})
        nav = book.add_format({"font_size":10,"font_color":"#00695f","underline":1,"valign":"vcenter","text_wrap":True})
        banner = book.add_format({"font_size":11,"bold":True,"bg_color":"#dcefe9","font_color":"#15443f","valign":"vcenter"})
        head = book.add_format({"font_size":10,"bold":True,"bg_color":"#235b70","font_color":"white","valign":"vcenter","text_wrap":True})
        formats = {}
        for shade in [0,1]:
            for kind, fmt in {"num":"0.0000","small":"0.000E+00","int":"#,##0","text":"General"}.items():
                formats[shade,kind] = book.add_format({"font_size":10,"font_color":"#132c37",
                    "bg_color":("#ffffff","#f2f7f9")[shade],"valign":"vcenter","num_format":fmt})
        for n in range(1,13):
            name=sheet_name(n)
            page=book.add_worksheet(name)
            page.set_tab_color("#235b70" if n<=6 else "#148475")
            page.hide_gridlines(2)
            page.set_zoom(85)
            page.set_landscape()
            page.fit_to_pages(1,0)
            pos=next(k for k,s in enumerate(index) if s.startswith(f"Supp_Table{n}.csv "))
            _,figure,description=re.split(r" +\| +",index[pos],maxsplit=2)
            page.merge_range(0,0,0,5,f"Table {n}    /    {figure}    /    {description.split('. Rows')[0]}",title)
            page.set_row(0,39)
            page.merge_range(1,0,1,5,index[pos+1],note)
            page.set_row(1,max(45, 16*math.ceil(len(index[pos+1])/95)))
            blocks=list(sections(n))
            start=3+math.ceil(len(blocks)/3)
            page.freeze_panes(start,1)
            row=start
            widths=[19]*max(6,max(len(fields) for _,_,fields,_ in blocks))
            for j,(panels,section,fields,data) in enumerate(blocks):
                topic=section.replace("_"," ").replace("tf ","TF ").replace("cpgs","CpGs").replace("zeb ","ZEB ").replace("ctcf ","CTCF ").replace("aif1 ","AIF1 ")
                topic=topic[0].upper()+topic[1:]
                r,c=2+j//3,2*(j%3)
                page.merge_range(r,c,r,c+1,"",nav)
                page.write_url(r,c,f"internal:'{name}'!A{row+1}",nav,f"{panels}   {topic}")
                page.set_row(r,24)
                page.merge_range(row,0,row,max(len(fields)-1,5),f"{panels}    {topic}     ({len(data):,})",banner)
                page.set_row(row,23)
                page.write_row(row+1,0,fields,head)
                page.set_row(row+1,34)
                for col,key in enumerate(fields):
                    widths[col]=max(widths[col],min(46,max(len(key)+2,max(len(v[col]) for v in data)+1)))
                for k,values in enumerate(data):
                    for col,v in enumerate(values):
                        kind="text"
                        if fields[col] not in ID_FIELDS and re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:e[+-]?\d+)?",v,re.I):
                            v=float(v)
                            kind="int" if v.is_integer() else "small" if abs(v)<.001 else "num"
                        page.write(row+2+k,col,v,formats[k%2,kind])
                row+=len(data)+3
            for col,w in enumerate(widths):
                page.set_column(col,col,w)
            page.set_footer("&LOncoTracer&R&A  /  &P")
            print(name,sum(len(t[-1]) for t in blocks),flush=True)
    with ZipFile(path) as z:
        assert z.testzip() is None


def check_workbook(path=TARGET):
    """Read back each data block and compare every cell with its matching CSV record."""
    import openpyxl
    book=openpyxl.load_workbook(path,read_only=True,data_only=True)
    try:
        assert book.sheetnames==[sheet_name(i) for i in range(1,13)]
        for n in range(1,13):
            blocks=list(sections(n))
            page=book[sheet_name(n)]
            rows=iter(page.values)
            for _ in range(3+math.ceil(len(blocks)/3)):
                next(rows)
            for panel, key, names, data in blocks:
                caption=next(rows)[0]
                assert caption.startswith(panel+"    ") and caption.endswith(f"({len(data):,})")
                assert list(next(rows)[:len(names)])==names
                for i, expected in enumerate(data):
                    actual=next(rows)
                    for col,v in enumerate(expected):
                        item=actual[col]
                        if isinstance(item,(float,int)):
                            assert math.isclose(float(v),item,rel_tol=1e-13),(n,key,i,names[col],v,item)
                        else:
                            assert (item or "")==v,(n,key,i,names[col],v,item)
                assert not any(next(rows,()))
            assert not any(any(r) for r in rows)
    finally:
        book.close()


if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=TARGET.parent) as tmp:
        path=Path(tmp)/TARGET.name
        make(path)
        check_workbook(path)
        path.replace(TARGET)
