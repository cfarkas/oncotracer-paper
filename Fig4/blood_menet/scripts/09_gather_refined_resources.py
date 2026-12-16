#!/usr/bin/env python3
"""Fetch the additional curated marrow matrix with checksum and atomic validation."""
import argparse
import gzip
import os
from pathlib import Path
import subprocess
from refined_common import BASE,sha,stamp,write_json,now

NAME="GSE63409_series_matrix.txt.gz"
URL="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/GSE63409/matrix/"+NAME
SIZE=294646854
SHA256="3cc36d32893ea7fbfd724653281142ad2d72128d7ce036ee1821ba8c760de1e7"

def validate(path):
 if path.stat().st_size!=SIZE or sha(path)!=SHA256:raise ValueError("Size or SHA256 mismatch: "+str(path))
 with gzip.open(path,"rb") as f:
  for _ in iter(lambda:f.read(8*1024**2),b""):pass

def gather(destination):
 destination=Path(destination).expanduser().resolve();destination.mkdir(parents=True,exist_ok=True)
 target=destination/NAME;partial=target.with_name(NAME+".part")
 if target.exists():
  validate(target)
 else:
  # A failed HTTP response is never renamed to a complete dataset.
  partial.unlink(missing_ok=True)
  try:
   subprocess.run(["curl","--fail","--location","--retry","5","--retry-all-errors",
    "--connect-timeout","30","--output",str(partial),URL],check=True)
   validate(partial);partial.replace(target)
  except BaseException:
   partial.unlink(missing_ok=True);raise
 receipt=dict(completed_at=now(),url=URL,validated_gzip_crc=True,resource=stamp(target))
 write_json(destination/"GSE63409_download.json",receipt)
 # The experiment uses a stable link when an alternate destination is requested.
 expected=BASE/"raw_data"/NAME;expected.parent.mkdir(parents=True,exist_ok=True)
 if target!=expected.resolve():
  if expected.exists():validate(expected)
  else:expected.symlink_to(target)
 print("Verified",target,flush=True)
 return target

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--destination",type=Path,default=BASE/"raw_data",help="Full path for the additional matrix")
 a=p.parse_args();gather(a.destination)
if __name__=="__main__":main()
