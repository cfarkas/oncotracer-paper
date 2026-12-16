"""Compare every ADC sample and calling-relevant calibration after POD5 conversion.

Run with the isolated pod5_env Python. The source and converted files are read
only. JSON contains counts and deltas, not signal values or patient sequences.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import pod5

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pod5", type=Path, required=True)
    p.add_argument("--blow5", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    expected = {}
    acquisition_ids = set()
    with pod5.Reader(args.pod5) as reader:
        for read in reader.reads():
            read_id = str(read.read_id)
            if read_id in expected:
                raise ValueError("Duplicate source read ID")
            expected[read_id] = dict(sha256=hashlib.sha256(np.asarray(read.signal, dtype="<i2").tobytes()).hexdigest(), samples=read.num_samples, offset=read.calibration.offset, scale=read.calibration.scale, sample_rate=read.run_info.sample_rate)
            acquisition_ids.add(read.run_info.acquisition_id)
    command = [str(ROOT / "tools/slow5tools/slow5tools"), "view", "--to", "slow5", "-t", "1", str(args.blow5)]
    observed = set()
    max_offset_difference = 0.
    max_relative_scale_difference = 0.
    total_adc_samples = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".log").open("w") as log:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, text=True)
        try:
            for line in proc.stdout:
                if line.startswith(("#", "@")):
                    continue
                fields = line.rstrip("\n").split("\t")
                rid = fields[0]
                if rid in observed or rid not in expected:
                    raise ValueError("Duplicated or unexpected converted ID")
                original = expected[rid]
                signal = np.fromstring(fields[7], dtype="<i2", sep=",")
                if len(signal) != int(fields[6]) or len(signal) != original["samples"]:
                    raise ValueError("Signal length mismatch")
                if hashlib.sha256(signal.tobytes()).hexdigest() != original["sha256"]:
                    raise ValueError("ADC signal mismatch")
                offset_delta = abs(float(fields[3]) - original["offset"])
                scale = float(fields[4]) / float(fields[2])
                scale_delta = abs(scale - original["scale"]) / original["scale"]
                if float(fields[5]) != original["sample_rate"]:
                    raise ValueError("Sampling rate mismatch")
                if offset_delta > 1e-5 or scale_delta > 1e-5:
                    raise ValueError("Calibration mismatch beyond ASCII precision")
                max_offset_difference = max(max_offset_difference, offset_delta)
                max_relative_scale_difference = max(max_relative_scale_difference, scale_delta)
                total_adc_samples += len(signal)
                observed.add(rid)
            if proc.wait() != 0:
                raise RuntimeError("slow5tools view failed")
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
    if observed != set(expected):
        raise ValueError("Missing converted reads")
    result = dict(status="passed", source=str(args.pod5.resolve()), converted=str(args.blow5.resolve()), pod5_version=pod5.__version__, reads_checked=len(observed), adc_samples_checked=total_adc_samples, all_ADC_samples_identical=True, all_read_ids_identical=True, sample_rates_identical=True, max_offset_difference=max_offset_difference, max_relative_scale_difference=max_relative_scale_difference, source_acquisition_ids=len(acquisition_ids), caveat="blue-crab writes one BLOW5 header group. This validation confirms per-read signal, calibration and sampling rate; other acquisition metadata are not used to assert lossless metadata conversion.")
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
