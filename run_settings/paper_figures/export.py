"""Export labeled panels from the canonical vector PDFs and write manuscript legends."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import tempfile

import pymupdf as pdf
from legends import manuscript_legend

PAPER = Path(__file__).resolve().parents[2]
DPI = 300
PANELS = {"Fig1": "ABC", "Fig2": "ABCDE", "Fig3": "ABCDE", "Fig4": "ABCDEFG", "Fig5":"ABCDEFGHIJ", "Fig6":"ABCDEFGHIJK",
          "Supp1": None, "Supp2": "ABCD", "Supp3": "ABCD", "Supp4": "ABCD", "Supp5": "ABCDEFG", "Supp6":"ABCDEFGH"}
TITLE_SIZE = {"Fig1": 20, "Fig2": 14.5, "Fig3": 21, "Fig4": 25,
              "Supp1": 14, "Supp2": 14.5, "Supp3": 14.5, "Supp4": 14.5}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def headings(page, folder):
    found = {}
    for block in page.get_text("dict", flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if abs(span["size"] - TITLE_SIZE[folder]) > .4:
                    continue
                label = span["text"].strip().split(maxsplit=1)
                if not label or len(label[0]) != 1 or label[0] not in PANELS[folder]:
                    continue
                key = label[0]
                if key in found:
                    raise ValueError(f"Duplicate panel heading {folder} {key}")
                found[key] = pdf.Rect(span["bbox"])
    if set(found) != set(PANELS[folder]):
        raise ValueError(f"Expected panels {PANELS[folder]} in {folder}, found {sorted(found)}")
    return found


def regions(page, folder):
    # All coordinates are PDF points from the top left. Row boundaries follow the
    # rendered headings, including when extra cohort members change figure height.
    if folder in ("Supp3","Fig5","Fig6","Supp6"):
        coordinates=json.loads((PAPER/folder/"provenance/panels.json").read_text())
        if "".join(coordinates)!=PANELS[folder]:raise ValueError("Unexpected panel order for "+folder)
        bounds={key:[pdf.Rect(*rect) & page.rect] for key,rect in coordinates.items()}
        if any(b[0].is_empty for b in bounds.values()):raise ValueError("Empty panel in "+folder)
        return bounds
    if folder in ("Supp1", "Supp5"):
        base = PAPER / folder
        manifest = (base / "strong_fusions/figure_manifest.json" if folder == "Supp1"
                    else base / "provenance/rendering.json")
        layout = json.loads(manifest.read_text())
        entries = layout["overview_panels"]
        if folder == "Supp1":
            expected = [p["event_id"] for p in layout["pages"]]
            if [v["event_id"] for v in entries] != expected:
                raise ValueError("Rearrangement panel order differs from the evidence manifest")
        elif "".join(v["panel"] for v in entries) != PANELS[folder]:
            raise ValueError("Incomplete diagnostic benchmark layout")
        boxes = {v["panel"]: [pdf.Rect(v["box"])] for v in entries}
        if len(boxes) != len(entries) or not boxes or any(
            not re.fullmatch("[A-Z]+", key) or not page.rect.contains(box[0]) or box[0].is_empty
            for key, box in boxes.items()
        ):
            raise ValueError("Invalid publication panel bounds in " + folder)
        return boxes
    a = headings(page, folder)
    w, h = page.rect.width, page.rect.height
    def top(key, pad=5):
        return max(0, a[key].y0 - pad)
    def rectangle(x0, y0, x1, y1):
        return [pdf.Rect(x0, y0, x1, y1)]
    if folder in ("Fig2", "Supp2", "Supp3"):
        labels = PANELS[folder]
        cuts = [0, *(top(k, 1 if folder == "Supp3" else 3.5) for k in labels[1:]), h]
        return {k: rectangle(0, cuts[i], w, cuts[i+1]) for i,k in enumerate(labels)}
    if folder == "Fig1":
        x, y = a["B"].x0 - 2.5, top("C", 6)
        return {"A": rectangle(0,0,x,y), "B": rectangle(x,0,w,y), "C": rectangle(0,y,w,h)}
    if folder == "Fig3":
        y, e = top("B", 7), top("E", 7)
        c, d = a["C"].x0 - 5, a["D"].x0 - .5
        return {"A": rectangle(0,0,w,y), "B": rectangle(0,y,c,e),
                "C": rectangle(c,y,d,e), "D": rectangle(d,y,w,e), "E": rectangle(0,e,w,h)}
    if folder == "Fig4":
        b,d,f,g = (top(k, 7) for k in "BDFG")
        x = .348*w
        return {"A": rectangle(0,0,w,b), "B": rectangle(0,b,x,d), "C": rectangle(x,b,w,d),
                "D": rectangle(0,d,x,f), "E": rectangle(x,d,w,f), "F": rectangle(0,f,w,g),
                "G": rectangle(0,g,w,h)}
    if folder == "Supp4":
        b, d, c = a["B"].x0 - 1.5, a["D"].x0 - 2, top("C", 4)
        return {"A": rectangle(0,0,b,c), "B": rectangle(b,0,d,c),
                "C": rectangle(0,c,d,h), "D": rectangle(d,0,w,h)}
    raise ValueError(folder)


def save_panel(source, index, boxes, destination):
    # Clip in a temporary document so other panels' text and image objects are
    # excluded from the standalone PDF. Preserve the native vectors and fonts.
    with pdf.open() as assembled:
        w = max(b.width for b in boxes)
        h = sum(b.height for b in boxes)
        out = assembled.new_page(width=w, height=h)
        offset = 0
        for box in boxes:
            with pdf.open() as part:
                part.insert_pdf(source, from_page=index, to_page=index)
                page = part[0]
                page.clip_to_rect(box)
                page.set_cropbox(box)
                out.show_pdf_page(pdf.Rect(0,offset,box.width,offset+box.height), part, 0)
            offset += box.height
        assembled.save(destination, garbage=4, deflate=True)
    with pdf.open(destination) as saved:
        page = saved[0]
        if len(saved) != 1 or not page.get_text().strip() or min(page.rect.width,page.rect.height) < 35:
            raise ValueError("Invalid panel export: " + str(destination))
        pixels = page.get_pixmap(dpi=DPI, alpha=False)
        pixels.save(destination.with_suffix(".png"))
        return [pixels.width,pixels.height]


def export(folder, *, legends_only=False):
    base = PAPER / folder
    stem = ("Figure_" if folder.startswith("Fig") else "Supplementary_Figure_") + folder[-1]
    source = base / (stem + ".pdf")
    artifact = base / "subpanels"
    provenance = base / "provenance"
    provenance.mkdir(exist_ok=True)
    record = provenance / "subpanels.json"
    with (provenance / ".subpanels.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pdf.open(source) as doc:
            story = manuscript_legend(folder, PAPER, len(doc))
            if len(doc) != 1:
                raise ValueError("Expected a single published figure page: " + folder)
            digest = sha(source)
            previous = json.loads(record.read_text()) if record.exists() else {}
            recipe = {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("legends.py"))}
            legend = base / (stem + "_legend.txt")
            if (previous.get("source_sha256") == digest and previous.get("export_code") == recipe
                    and legend.exists() and legend.read_text() == story+"\n"
                    and all((artifact/f).is_file() and sha(artifact/f) == h for f,h in previous["files"].items())):
                return
            if legends_only:
                # Reuse exports only after checking the full artwork and every existing panel.
                raw = previous.get("files", {})
                if not (previous.get("source_sha256") == digest and raw and previous["dpi"] == DPI
                        and all(sha(artifact/f) == h for f,h in raw.items())):
                    raise ValueError("Full panel export required for " + folder)
                legend.write_text(story + "\n")
                previous.update(legend_sha256=sha(legend), legend_code=recipe["legends.py"])
                previous["export_code"]["legends.py"] = recipe["legends.py"]
                record.write_text(json.dumps(previous, indent=2)+"\n")
                print(folder, "legend and existing panel checksums verified")
                return
            with tempfile.TemporaryDirectory(dir=base, prefix=".panel-export-") as temporary:
                staging = Path(temporary)
                files, panels = {}, []
                for index, page in enumerate(doc):
                    for key, boxes in regions(page, folder).items():
                        ident = f"{stem}_{key}"
                        dest = staging / (ident + ".pdf")
                        pixels = save_panel(doc, index, boxes, dest)
                        for path in (dest, dest.with_suffix(".png")):
                            files[path.name] = sha(path)
                        panels.append(dict(panel=key, source_page=index+1, stem=ident, pixels=pixels,
                                           source_boxes_pt=[list(box) for box in boxes]))
                if sha(source) != digest:
                    raise ValueError("Main figure changed during panel export: " + folder)
                artifact.mkdir(exist_ok=True)
                for name in files:
                    (staging/name).replace(artifact/name)
                for name in set(previous.get("files", {})) - set(files):
                    if Path(name).name != name or not name.startswith(stem+"_"):
                        raise ValueError("Unexpected prior panel name")
                    (artifact/name).unlink(missing_ok=True)
                (staging/"legend.txt").write_text(story+"\n")
                (staging/"legend.txt").replace(legend)
                data = dict(figure=folder, source=source.name, source_sha256=digest, pages=len(doc),
                            dpi=DPI, export_code=recipe, panels=panels, files=files, legend=legend.name,
                            legend_sha256=sha(legend))
                (staging/"manifest.json").write_text(json.dumps(data,indent=2)+"\n")
                (staging/"manifest.json").replace(record)
                print(f"{folder}: {len(panels)} panel PDFs and PNGs; {legend.name}", flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="+", choices=PANELS)
    parser.add_argument("--legends-only", action="store_true")
    args = parser.parse_args()
    for name in args.figures:
        export(name, legends_only=args.legends_only)

