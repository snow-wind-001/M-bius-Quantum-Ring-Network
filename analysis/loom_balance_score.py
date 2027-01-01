"""Summaries under the E32B fee and retention criteria."""
import json

from experiments.loom_balance import FILE, SCORE, ARMS, SEEDS, lock
from analysis.loom_score import compare


if __name__ == '__main__':
    assert json.loads(FILE.read_bytes())['inputs']==lock()
    compare(FILE,SCORE,SEEDS,ARMS,'mix',ARMS[1:])
