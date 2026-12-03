"""Archive numeric experiment records without publishing source media."""
import argparse
import gzip
from pathlib import Path
import shutil

from camera_glasses.experiments.records import write_json
from tools.experiments.validate_run import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run, output = Path(args.run), Path(args.output)
    verification = validate(run)
    output.mkdir(parents=True, exist_ok=False)
    for name in ('config.json', 'input-config.json', 'provenance.json', 'source-manifest.json', 'design.json',
                 'skipped.json', 'summary.json', 'status.json', 'region-effects.json'):
        if (run / name).is_file():
            shutil.copy2(run / name, output / name)
    with (run / 'predictions.jsonl').open('rb') as source, (output / 'predictions.jsonl.gz').open('xb') as target:
        target.write(gzip.compress(source.read(), mtime=0))
    if gzip.decompress((output / 'predictions.jsonl.gz').read_bytes()) != (run / 'predictions.jsonl').read_bytes():
        raise ValueError('Compressed records changed')
    write_json(output / 'validation.json', verification)
    print(verification)


if __name__ == '__main__':
    main()
