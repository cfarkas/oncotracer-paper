#!/usr/bin/env python3
"""Run frozen caller code using the verified shared or local SUP5.2 model cache.

Only model-location configuration is supplied. Model hashes, scientific options
and all original caller receipts remain unchanged. Existing shared paths are
preserved so the current analysis can be replayed without invalidating caches.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from gather_dorado_sup52_models import resolve_models, identity

BASE=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['pilot','controls'])
    parser.add_argument('--plan',action='store_true')
    args,remaining=parser.parse_known_args()
    if remaining and remaining[0]=='--':remaining=remaining[1:]
    selected=resolve_models(verify_only=True,write_receipt=False)
    path=BASE/'scripts/03_basecall_pilot.py' if args.stage=='pilot' else BASE/'raw_data/public_validation/run_controls.py'
    record=dict(stage=args.stage,launcher=identity(__file__),frozen_caller=identity(path),
        model_resolver=selected['helper'],model_manifest=selected['manifest'],
        verified_model_files=selected['verified_files'],model_source=selected['source'],
        base_model=selected['base_model'],modified_model=selected['modified_model'],
        arguments=remaining,scientific_options_changed=False,
        model_location_configuration_only=True,shared_directory_written=False)
    if args.plan:
        print(json.dumps(record,indent=2));return
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('frozen_'+args.stage+'_caller',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if args.stage=='pilot':
        module.MODEL=Path(selected['base_model']);module.MOD=Path(selected['modified_model'])
    else:
        # pathlib's prefix / absolute path leaves the absolute path unchanged.
        module.MODEL_NAMES['dorado_v52']=(selected['base_model'],selected['modified_model'])
    sys.argv=[str(path),*remaining]
    module.main()
    record['status']='complete'
    (BASE/'provenance'/('launcher_'+args.stage+'.json')).write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':main()
