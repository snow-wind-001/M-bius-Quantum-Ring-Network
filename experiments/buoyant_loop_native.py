"""Independent full-stack evaluation. Bypass every frozen-activation cache at inference."""

from __future__ import annotations

from hashlib import sha256
import json

from experiments.buoyant_loop_train import study, Engine, OUT as FIRST

OUT = FIRST.with_name('buoyant_loop_native.json')


class Native(Engine):
    """Training still freezes earlier blocks. The whole model is executed for assessment."""

    def final(self, rows: list, full: bool = True):
        return super().final(rows, full=True)


def rerun(engine: Engine) -> dict:
    # Independent path for timing and output. Do not overwrite the cached evaluation.
    native = Native.__new__(Native)
    native.__dict__.update(engine.__dict__)
    current = study(native, output=OUT)
    saved = json.loads(FIRST.read_bytes())
    changes = {}
    for arm, run in current['runs'].items():
        changes[arm] = {}
        for key in native.cardsets:
            references = saved['runs'][arm][key]['ids']
            changes[arm][key] = sum(
                a[0] != b[0] for a, b in zip(references, run[key]['ids'], strict=True)
            )
    current['cached_differences'] = changes
    current['cache_reference'] = sha256(FIRST.read_bytes()).hexdigest()
    OUT.write_text(json.dumps(current, allow_nan=False) + '\n')
    return current


if __name__ == '__main__':
    from experiments.buoyant_loop_lora import boot

    rerun(boot())
