"""Synthetic privacy regression test. Only the reference may contribute sequence to the BAM."""
import csv
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


def build(dest):
    import shutil
    prefix = Path(os.environ.get("HTSLIB_PREFIX", Path(shutil.which("samtools")).resolve().parents[1]))
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                    f"-I{prefix}/include", HERE / "reference_projection.cpp", f"-L{prefix}/lib",
                    f"-Wl,-rpath,{prefix}/lib", "-lhts", "-o", dest], check=True)


class TestProjection(unittest.TestCase):
    def test_synthetic(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            prog = d / "executable"
            build(prog)
            ref = d / "genome.fa"
            seq = "ACGT" * 25010
            ref.write_text("".join(f">chr{j}\n{seq}\n" for j in range(1, 23)))
            subprocess.run(["samtools", "faidx", ref], check=True)
            hdr = "@HD\tVN:1.6\tSO:coordinate\n" + "".join(
                f"@SQ\tSN:chr{j}\tLN:{len(seq)}\n" for j in range(1, 23))
            source = hdr + "@RG\tID:secret\tSM:private\n"
            # The deletion crosses the bin boundary. Both ends of this fragment have private tags.
            source += ("hidden\t16\tchr1\t99997\t42\t2S3M1I1X2D3M1S\t*\t0\t0\tTTTTTTTTTTT\tIIIIIIIIIII"
                       "\tNM:i:4\tRG:Z:secret\tSA:Z:private\tMM:Z:T+m,0;\tML:B:C,200\n")
            source += "one\t99\tchr2\t2\t50\t4=\t=\t50\t52\tCGTA\tCCCC\tAS:i:4\n"
            for flag, quality in [(0,19),(256,60),(1024,60),(2048,60),(512,60)]:
                source += f"discard\t{flag}\tchr2\t3\t{quality}\t4M\t*\t0\t0\tTTTT\tIIII\n"
            source += "hidden\t4\t*\t0\t0\t*\t*\t0\t0\tGGGG\tIIII\n"

            def write_bam(path, sam):
                subprocess.run(["samtools","view","--no-PG","-b","-o",path,"-"], input=sam,
                               check=True, text=True)

            write_bam(d / "in.bam",source)
            out = d / "out.bam"
            args = [prog,"project",ref,d / "in.bam",out,d / "coverage.tsv"]
            projected = subprocess.check_output(args,text=True)
            self.assertEqual(projected.strip(),"8\t2\t11")
            self.assertEqual(subprocess.check_output([prog,"verify",ref,out],text=True).strip(),"2\t2\t11")
            data=subprocess.check_output(["samtools","view","--no-PG","-h",out],text=True)
            for token in ["secret","private","hidden","@PG","@RG","NM:","MM:","ML:","AS:","SA:"]:
                self.assertNotIn(token, data)
            values=[r.split("\t") for r in data.splitlines() if not r.startswith("@")]
            self.assertEqual(values[0],["r1","0","chr1","99997","255","7M","*","0","0","ACGTACG","*"])
            self.assertEqual(values[1][9],"CGTA")
            with (d / "coverage.tsv").open() as f:
                counts=[int(r["aligned_bases"]) for r in csv.DictReader(f,delimiter="\t")]
            self.assertEqual(counts[:3],[4,3,4])
            for edit in [data.replace("ACGTACG","TCGTACG"),data.replace("r1\t0","priv\t0"),
                         data.replace("ACGTACG\t*","ACGTACG\t*\tNM:i:0")]:
                write_bam(d/"altered.bam",edit)
                self.assertNotEqual(subprocess.run([prog,"verify",ref,d/"altered.bam"],
                                                    capture_output=True).returncode,0)


if __name__ == "__main__":
    unittest.main()
