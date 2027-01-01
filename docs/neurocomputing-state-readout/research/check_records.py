"""Read archived results, check principal tables and recalculate the coverage bound."""
from hashlib import sha256
from pathlib import Path
from statistics import mean
import csv
import gzip
import json
from math import isclose
from recount import INPUT, EXPORT, read


def get_table_rows() -> dict:
    rows = {}
    go = read('readout_go')
    assert len(set(go['seeds']))==32 and len(go['substituted'])==29
    assert go['overlap']['layout_overlap']==0 and go['overlap']['prior_role_overlap']==1
    for seed in go['seeds']:
        with gzip.open(INPUT/'readout_go'/f'{seed}.json.gz','rt') as f:
            sample = json.load(f)
        assert sample['seed']==seed and sample['plan']==go['plan_hash']
    for model in ['combined','shared_isolated','fixed']:
        for grouping in ['complete','balanced']:
            name = model + '_' + grouping
            entry = go['summary'][name]
            e,v=entry['events'],entry['mean']
            rows[name] = [e[k] for k in ('C_by64','D_first','D_by64','retained','joint')]
            rows[name] += [round(v['online']*100,2),v['cost']]
    assert [row[4] for row in rows.values()] == [32,3,32,20,32,32]
    paired = read('readout_pairs')
    for s in paired['records']:
        with gzip.open(INPUT/'readout_pairs'/f"{s['seed']}.json.gz",'rt') as f:
            sample=json.load(f)
        assert sample['seed']==s['seed']
        for key in ['a','b','product','complete']:
            assert sample['runs'][key]['correlation']==s['runs'][key]['correlation']
    for name,count in zip(['complete','a','b','product'],[32,18,20,1]):
        path = [s['runs'][name]['metrics'] for s in paired['records']]
        assert all(p['D_growth']==p['joint'] for p in path)
        assert sum(p['joint'] for p in path)==count
        rows['pair_'+name] = [paired['summary'][name]['energy'][0],count,
            sum(p['D_by64'] for p in path),round(100*mean(p['online'] for p in path),2)]
    with (EXPORT/'pairs.csv').open() as f:
        cases=[s for s in csv.DictReader(f) if s['group'] in ('a','b','product')]
    assert sum(s['rawPass']==s['admitted'] for s in cases)==92
    example = {int(s['seed']):s for s in cases if s['group']=='a'}
    for seed in [34013,34055]:
        assert float(example[seed]['energy'])==.5625 and float(example[seed]['pairMin'])==.75
    assert example[34013]['admitted']=='0' and example[34055]['admitted']=='1'
    replay=read('bridge_shadow')['summary']
    for name in ('legacy','early','late','fixed'):
        s=replay[name]
        rows['timing_'+name]=[s['joint'], round(100*s['mean']['hits']/512,2),s['mean']['labels'],s['mean']['responses']]
    assert [replay[k]['joint'] for k in ('legacy','early','late','fixed')]==[5,20,32,32]
    recall=read('readout_capacity')
    assert len(recall['seeds'])==32
    for s in recall['seeds']:
        traces=s['runs']
        assert traces['12/dual/blocked']['n80']==480
        for row in traces['12/dual/blocked']['trace']:
            if row['t']<=464:
                assert row['word']<=.5
    assert recall['contrasts']['n80']=={'mean':315.5,'ci95':[310.5,320.5]}
    for key, entry in recall['summary'].items():
        h=entry['horizons']
        rows[key] = [round(100*h[t]['word'],2) for t in ('64','256','512')]
        rows[key] += [round(100*h['512']['mean'],2),h['512']['pass_count'],h['512']['restricted'],round(100*entry['online'],2)]
    pen=read('readout_pen')
    assert pen['contrasts']['UV/intact/separate']['delta_T64']['mean']==46.75
    for key,entry in pen['summary'].items():
        rows[key] = [round(100*entry[t][m],2) for m in ('score64','return_score','endpoint') for t in ('C','D')]
        rows[key] += [entry['joint'],entry['C']['hits'],entry['D']['hits'],mean(entry[t]['T64'] for t in ('C','D'))]
    assert [rows['PQ/intact/'+m][6] for m in ('scalar','affine','separate','duplicate','cumulative')]==[0,0,32,32,32]
    clear=read('readout_clear_summary')
    for name,digest in clear['source_sha256'].items():
        assert sha256((INPUT/name).read_bytes()).hexdigest()==digest
    for name in ('shared','separate','narrow','decay','gru','gru_replay'):
        s=clear['forward'][name]
        assert s['hits_all_final']==0
        rows['language_'+name]=[round(100*x,2) for x in s['final_by_band'][0]+[s['macro_by_band'][i] for i in (0,3)]+[s['bwt']]]+[s['costs']['trainable']]
    ctrl=clear['posthoc_normalized_decay']
    assert ctrl['exam_predictions']==102400 and ctrl['changed_predictions']==0
    assert isclose(clear['forward']['binary_private_minus_shared']['delta'][0],.301318359375)
    return rows


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled.')
    print(json.dumps(get_table_rows(),indent=2))
