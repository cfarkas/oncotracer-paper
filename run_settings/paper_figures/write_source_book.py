"""Write named, filterable worksheets with numerical checks before replacement."""

from pathlib import Path
import tempfile
import openpyxl
import pandas as pd


def write_book(dest, title, frames, supp=False, format_sheet=None):
    names = [k for k, _, _ in frames]
    assert len(set(names)) == len(names) and max(map(len, names)) <= 31
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        book = Path(tmp) / dest.name
        with pd.ExcelWriter(
            book,
            engine="xlsxwriter",
            engine_kwargs={"options": {"strings_to_formulas": False, "strings_to_urls": False}},
        ) as writer:
            wb = writer.book
            top = wb.add_format(
                {
                    "bg_color": "#143E59",
                    "font_color": "white",
                    "bold": True,
                    "font_size": 13,
                    "valign": "vcenter",
                }
            )
            note = wb.add_format(
                {"bg_color": "#EDF3F7", "font_color": "#223F52", "text_wrap": True, "valign": "vcenter"}
            )
            header = wb.add_format(
                {"bg_color": "#266C78", "font_color": "white", "bold": True, "valign": "vcenter"}
            )
            val = wb.add_format({"num_format": "0.00000"})
            prob = wb.add_format({"num_format": "0.0000E+00"})
            for name, info, table in frames:
                table = table.reset_index(drop=True)
                table.to_excel(writer, sheet_name=name, index=False, startrow=3, header=False)
                ws = writer.sheets[name]
                ws.hide_gridlines(2)
                ws.set_tab_color(
                    "#266C78"
                    if name.startswith(("A-B", "A ", "B ", "C ", "D ", "E ", "F ", "G ", "H "))
                    else "#487DA3"
                )
                last = min(7, len(table.columns) - 1)
                ws.merge_range(0, 0, 0, last, title + "   " + name, top)
                ws.merge_range(1, 0, 1, last, info, note)
                ws.set_row(0, 25)
                ws.set_row(1, 52 if not supp else 38)
                ws.set_row(2, 20)
                for j, k in enumerate(table.columns):
                    ws.write(2, j, k, header)
                    width = min(
                        54,
                        max(
                            33 if len(table.columns) < 4 else 15,
                            len(k) + 5,
                            int(table[k].astype(str).str.len().max()) + 2,
                        ),
                    )
                    if name == "Sources" and k in ("sha256", "filtered_sha256", "url"):
                        width = 75
                    ws.set_column(
                        j,
                        j,
                        width,
                        (
                            prob
                            if k
                            in ("p", "q", "holm", "holm_p", "holm_all", "adjusted_p", "p_Holm", "q_BH")
                            or k.endswith(("_q", "_p"))
                            or k.startswith(("p_", "q_", "holm_"))
                            else (val if pd.api.types.is_float_dtype(table[k]) else None)
                        ),
                    )
                if format_sheet:
                    format_sheet(ws, table)
                ws.autofilter(2, 0, len(table) + 2, len(table.columns) - 1)
                ws.freeze_panes(3, 1)
                ws.set_landscape()
                ws.fit_to_pages(1, 0)
        wb = openpyxl.load_workbook(book, read_only=True, data_only=True)
        assert wb.sheetnames == [k for k, _, _ in frames]
        for k, _, df in frames:
            assert wb[k].max_row == len(df) + 3
        wb.close()
        book.replace(dest)
    print(len(frames), "verified worksheets in", dest)
