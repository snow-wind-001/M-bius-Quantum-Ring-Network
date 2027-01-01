"""Prepare a fresh E8 cohort for the E9 switch study without reusing evaluation seeds."""
import argparse
import json

from experiments.factor_online import course, run, questions, inputs, ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    seed = parser.parse_args().seed
    if seed not in range(9301, 9333):
        raise ValueError('Use a fresh prefix')
    event, forms = inputs()
    data = course(seed, event, forms)
    log = run(seed, 'factor', data, event, forms, questions(), dev=False, export=True)
    out = dict(seed=seed, base=data[1], prefixes=[[e.moves[:, :4].tolist() for e in b] for b in data[2]],
               results=[log], gate=data[0].search.selected)
    (ROOT/'.external'/f'weave_prefix_{seed}.json').write_text(json.dumps(out,allow_nan=False))
    print(seed, out['gate'], log['cost']['primary'])


if __name__ == '__main__':
    main()
