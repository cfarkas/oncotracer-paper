"""Write one POD5 containing only uniquely assigned passed parent molecules from both acquisitions."""
import hashlib
import json
import sys
import time
from pathlib import Path

import pod5
from pod5.repack import Repacker

HERE=Path(__file__).resolve().parent
PAPER=HERE.parents[1]
STATE=HERE/"state"


def main(sample):
    wanted=set((STATE/"parent_ids"/(sample+".txt")).read_text().splitlines())
    directory=PAPER/"raw_data/ONT"/sample/"pod5_pass"
    directory.mkdir(parents=True,exist_ok=True)
    final=directory/(sample+".pod5")
    receipt=STATE/"signal"/(sample+".json")
    receipt.parent.mkdir(parents=True,exist_ok=True)
    if final.is_file() and receipt.exists():
        with pod5.Reader(final) as data:
            if set(data.read_ids)==wanted:return
    temporary=directory/(sample+".building.pod5")
    temporary.unlink(missing_ok=True)
    selected=set()
    raw=sorted({p.resolve() for p in (STATE/"signal_inputs"/sample).glob("*.pod5")})
    run_dirs={p.parents[2] for p in raw}
    # Normally all parents reside in the matching barcode or mixed pass files.
    # MinKNOW can retain a split molecule in a different raw bin. Match only exact UUIDs.
    def transfer(sources):
        for p in sources:
            with pod5.Reader(p) as reader:
                hits=wanted.intersection(reader.read_ids)
                if hits:
                    repack.add_selected_reads_to_output(handle,reader,hits)
                    selected.update(hits)
    with pod5.Writer(temporary) as writer:
        repack=Repacker()
        handle=repack.add_output(writer,check_duplicate_read_ids=True,merge_duplicate_reads=True)
        transfer(raw)
        if selected!=wanted:
            extra=sorted({p for r in run_dirs for p in r.glob("pod5_*/*/*.pod5")} - set(raw))
            transfer(extra)
        repack.set_output_finished(handle)
        repack.finish()
    with pod5.Reader(temporary) as data:
        ids=data.read_ids
        if len(set(ids))!=len(ids) or set(ids)!=selected or not selected:raise ValueError("Unverified raw signal membership")
    missing=sorted(wanted-selected)
    absent=receipt.with_suffix(".missing.txt")
    if missing:absent.write_text("\n".join(missing)+"\n")
    else:absent.unlink(missing_ok=True)
    temporary.replace(final)
    report=dict(sample=sample,requested=len(wanted),available=len(selected),missing=len(missing),input_files=len(raw),
                id_list_sha256=hashlib.sha256((STATE/"parent_ids"/(sample+".txt")).read_bytes()).hexdigest(),
                unique_POD5=str(final),output_bytes=final.stat().st_size,missing_file=str(absent) if missing else None)
    tmp=receipt.with_suffix(".tmp");tmp.write_text(json.dumps(report,indent=2)+"\n");tmp.replace(receipt)
    print(sample,report["available"],"unique physical molecules selected",flush=True)


if __name__=="__main__":
    main(sys.argv[1])
