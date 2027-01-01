"""Student-paired evaluations with and without changes in the usefulness of prior tasks."""
import json

from experiments.loom_switch import FILE, STATS, SEEDS, MODES, schedule, lock
from analysis.loom_score import compare


if __name__ == '__main__':
    assert json.loads(FILE.read_bytes())['inputs'] == lock()
    compare(FILE, STATS, SEEDS, MODES, 'share', MODES[1:], schedule)
