"""Verified local launch for the E28 teaching interface, including manual errors."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

from experiments import keel_live
from experiments.dune_live import Classroom, HOME, Journal, ROOT, Source
from mqr.studies.dune_agent import H, T
from mqr.studies.dune_forest import Forest


def validate(student: Forest) -> None:
    """Check every partial restriction against the currently confirmed coordinates."""
    for (u,v,key), remaining in student.partial.items():
        k = student.shortcuts.get((u,v), student.maps.get(u,{}).get(v))
        h = student.words.get(key)
        if k is not None:
            remaining &= T[k]
        if h is not None:
            remaining &= H[h]
        if not remaining:
            raise ValueError(f'新确认的关系与 {u} → {v} 的旧判词冲突。正式学生未变，请放弃本课，'
                             '核对私人约定。若旧判词有误，请换独立档案。')


class Reviewed(Journal):
    """Validate old evidence on the candidate copy before any accepted state reaches disk."""

    def pack(self, tutor: Classroom, records: list) -> bytes:
        if isinstance(tutor, Classroom):
            validate(tutor.school)
        return super().pack(tutor,records)


def main() -> None:
    opts = argparse.ArgumentParser()
    opts.add_argument('--name',default='personal')
    opts.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    opts.add_argument('--port',type=int,default=8828)
    args = opts.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,32}',args.name) or not 1024<=args.port<=65535:
        raise ValueError('Invalid ledger name or port')
    HOME.mkdir(exist_ok=True,parents=True)
    source = Source(args.device)
    keel_live.HTML = ROOT/'experiments/dune_tutor.html'
    try:
        service = Reviewed(HOME/(args.name+'.dat'),28901,source)
        keel_live.serve(service,args.port)
    finally:
        source.close()


if __name__=='__main__':
    main()
