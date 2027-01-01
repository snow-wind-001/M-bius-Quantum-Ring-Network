"""Run fresh local Qwen instructions without enumerated templates or GPU lookup tables."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import torch

from mqr.studies.inlet_loop import Live


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text', nargs='+', help='One or more instructions to apply in order')
    parser.add_argument('--bit', type=int, required=True, choices=(0, 1))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--mode', choices=('live', 'direct', 'cut'), default='live')
    parser.add_argument(
        '--direction',
        type=int,
        choices=(1, -1),
        default=1,
        help='Apply the same known direction to all requests',
    )
    parser.add_argument(
        '--addresses',
        type=int,
        nargs=2,
        choices=(0, 1),
        metavar=('A', 'B'),
        help='For two instructions, use the first result to select the second input',
    )
    parser.add_argument(
        '--next-direction',
        type=int,
        choices=(1, -1),
        help='Use a separate signed convention for the second address query',
    )
    args = parser.parse_args()
    if args.addresses is not None and len(args.text) != 2:
        parser.error('An address query requires two instruction strings')
    if args.next_direction is not None and args.addresses is None:
        parser.error('Use --next-direction with --addresses')
    torch.set_num_threads(1)
    start = perf_counter()
    qwen = Live(device=args.device)
    ready = perf_counter()
    if args.addresses is not None:
        from mqr.studies.inlet_agent import chain

        x = args.addresses + [args.bit]
        w = [args.direction, args.next_direction or args.direction]
        trace = {}
        action = chain(tuple(args.text), x, w, args.mode, scorer=qwen, trace=trace)
        route = trace['route']
        print(
            json.dumps(
                dict(
                    mode=args.mode,
                    w=w,
                    ready_s=ready - start,
                    route=route,
                    selected=x[route],
                    final=action,
                    stats=qwen.stats,
                    seconds=perf_counter() - ready,
                ),
                indent=1,
            )
        )
        return
    bit = args.bit
    records = []
    for text in args.text:
        t = perf_counter()
        gap = qwen.score(text, bit, args.mode)
        out = int(args.direction * gap > 0)
        records.append(dict(input=bit, contrast=gap, decision=out, seconds=perf_counter() - t))
        bit = out
    print(
        json.dumps(
            dict(
                mode=args.mode,
                direction=args.direction,
                ready_s=ready - start,
                steps=records,
                final=bit,
                stats=qwen.stats,
            ),
            indent=1,
            allow_nan=False,
        )
    )


if __name__ == '__main__':
    main()
