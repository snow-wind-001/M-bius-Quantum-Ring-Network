"""Reconstruct all E32C games with direct history indexing, including all unpaid verdicts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from analysis.loom_check import init, audit
from experiments.loom_switch import FILE, SEEDS, objects, schedule, lock

CHECK = FILE.with_name('loom_switch_check.json')


def main() -> None:
    data = json.loads(FILE.read_bytes())
    assert data['inputs'] == lock()
    channels, matrix, exam = objects()
    jobs = [('C', seed, row) for seed, row in zip(SEEDS, data['people'], strict=True)]
    args = matrix, exam, None, channels['semantic'], schedule
    counts, peak = Counter(), 0.
    with ProcessPoolExecutor(max_workers=3, initializer=init, initargs=args) as pool:
        for totals, error in pool.map(audit, jobs):
            counts.update(totals)
            peak = max(peak, error)
    result = dict(counts, maximum_parameter_error=peak)
    print(result)
    if CHECK.exists():
        assert result == json.loads(CHECK.read_bytes())
    else:
        CHECK.write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
