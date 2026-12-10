"""Shared paths, protocol validation and atomic metadata for the standalone bundle."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHOD_ORDER = ['HANDI','PSE','WSINDy','SINDy','PySR','EQL']
COLORS = dict(zip(METHOD_ORDER,['#50AAD8','#d06569','#C9A1CB','#D8A0A7','#F4B36B','#4AB4B2']))
CASE_IDS = ['9','14','57','39']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path,payload):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_name(path.name+'.tmp_'+str(os.getpid()))
    temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(temp,path)

def table(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def write_csv(path,rows):
    if not rows:
        return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def project(protocol,case):
    return ROOT/'experiments'/protocol/('case'+str(case))

def configuration(folder):
    folder = Path(folder).resolve()
    cfg = read(folder/'project_config.json')
    if cfg['protocol'] not in ['dt001','mixed_dt'] or cfg['case'] not in CASE_IDS:
        raise ValueError('Unknown protocol/case')
    expected = .01 if cfg['protocol']=='dt001' else .1 if cfg['case'] in ['9','39'] else .05
    if not math.isclose(cfg['dt'],expected,abs_tol=1e-14) or cfg['trajectories']!=12 or cfg['training_points']!=21:
        raise ValueError('This bundle is locked to the documented dt and 12x21 data design')
    if cfg['base_seed']!=42 or cfg['outer_seed']!=42 or cfg['data_seed']!=42:
        raise ValueError('Expected common seed42 / repeats42-51')
    if cfg['eval_dt'] != (.01 if cfg['protocol']=='dt001' else .005):
        raise ValueError('Evaluation dt differs from the documented protocol')
    return cfg

def data_folder(cfg):
    return ROOT.parents[1]/'power_systems'/f"{cfg['machines']}_machine"/'data'/('dt'+format(cfg['dt'],'g'))

def verify_dataset(cfg):
    import numpy as np
    folder = data_folder(cfg)
    manifest = read(folder/'dataset_manifest.json')
    if manifest['configuration'] != cfg:
        raise ValueError('Dataset/configuration differs: regenerate in a new bundle directory')
    for name,digest in manifest['files_sha256'].items():
        if sha(folder/name)!=digest:
            raise ValueError('Dataset file missing or changed: '+str(folder/name))
    meta = read(folder/'metadata.json')
    tag = cfg['case_tag']
    u = np.load(folder/f'{tag}_u.npy',allow_pickle=False)
    dense = np.load(folder/f'{tag}_evaluation_u.npy',allow_pickle=False)
    stride = int(round(cfg['dt']/cfg['eval_dt']))
    dimension = 2*cfg['machines']
    if u.shape!=(12,21,dimension) or dense.shape!=(12,20*stride+1,dimension):
        raise ValueError('Wrong dataset shape')
    np.testing.assert_array_equal(u,dense[:,::stride])
    if not np.isfinite(dense).all():
        raise ValueError('Nonfinite dataset values')
    if meta['dt_physical']!=cfg['dt'] or meta['evaluation_dt']!=cfg['eval_dt']:
        raise ValueError('Wrong metadata dt')
    current = sha(ROOT/'generate_power_data_fixed.py')
    recorded = meta['generator_sha256']
    localized = read(ROOT/'localization_sources.json')['generate_power_data_fixed.py']
    matches_localized_source = (recorded == localized['original_sha256']
                                and current == localized['english_sha256'])
    if recorded != current and not matches_localized_source:
        raise ValueError('Wrong generator revision')
    return folder,meta

def latest_result(protocol,case,repeats=10):
    folder = project(protocol,case)
    pointer = read(folder/('latest_full.json' if repeats==10 else 'latest_pilot.json'))
    work = Path(pointer['result_dir']).resolve()
    if not work.is_relative_to(folder/'results'):
        raise ValueError('Latest result pointer is outside this case project')
    return work,pointer
