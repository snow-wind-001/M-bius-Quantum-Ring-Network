"""Replay immutable E46 runs with JSON-compatible seed sequences."""
from __future__ import annotations

import argparse
import sys
from unittest.mock import patch

from analysis import strait46_stream as stream
from experiments import strait46_run as run, strait46_shared as shared


def main() -> None:
    """Check every array against its sealed counterpart and keep the original timings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('stream', 'shared'))
    target = stream if parser.parse_args().stage == 'stream' else shared
    for path in (target.OUT, target.OUT.with_suffix('.npz')):
        if not path.is_file():
            raise FileNotFoundError(path)
    # JSON decodes a tuple as a list. Keep old source files and numerical tests intact.
    with patch.object(run, 'SEEDS', list(run.SEEDS)), patch.object(sys, 'argv', sys.argv[:1]):
        target.main()
    print('Verified', target.OUT)


if __name__ == '__main__':
    main()
