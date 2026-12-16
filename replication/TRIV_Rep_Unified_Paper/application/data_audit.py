"""Stream the publisher's Criteo v2.1 file. No model fitting or causal estimation."""
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
import pandas as pd

EXPECTED_SHA = '2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc'
FEATURES = [f'f{i}' for i in range(12)]
BINARY = ['treatment', 'conversion', 'visit', 'exposure']

def audit(path, chunksize=200000):
    start = time.monotonic()
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''): h.update(block)
    if h.hexdigest() != EXPECTED_SHA:
        raise ValueError('Publisher checksum mismatch: use the pinned v2.1 file.')
    counts = np.zeros((2,2,2,2), dtype=np.int64)
    n = 0; missing = 0; nonfinite = 0
    mins = np.full(12, np.inf); maxs = -mins.copy()
    sums = np.zeros(12); sums2 = np.zeros(12)
    categorical = {f'f{i}': set() for i in [1,3,4,5,6,8,9,11]}
    for frame in pd.read_csv(path, chunksize=chunksize):
        if list(frame.columns) != FEATURES+BINARY:
            raise ValueError(f'Unexpected column order: {list(frame.columns)}')
        missing += int(frame.isna().sum().sum())
        x = frame[FEATURES].to_numpy(dtype=float)
        nonfinite += int((~np.isfinite(x)).sum())
        b = frame[BINARY].to_numpy()
        if not np.isin(b,[0,1]).all(): raise ValueError('Nonbinary label/treatment field')
        b = b.astype(np.int64)
        np.add.at(counts,tuple(b[:,j] for j in range(4)),1)
        mins=np.minimum(mins,x.min(axis=0)); maxs=np.maximum(maxs,x.max(axis=0))
        sums+=x.sum(axis=0); sums2+=np.square(x).sum(axis=0); n+=len(frame)
        for name, values in categorical.items(): values.update(frame[name].unique().tolist())
    marginals={name:int(np.take(counts,1,axis=i).sum()) for i,name in enumerate(BINARY)}
    return {'file_sha256':h.hexdigest(),'publisher_checksum_match':True,
        'rows':n,'columns':FEATURES+BINARY,'missing_cells':missing,
        'nonfinite_feature_cells':nonfinite,'binary_one_counts':marginals,
        'binary_one_rates':{k:v/n for k,v in marginals.items()},
        'control_exposed_rows':int(counts[0,:,:,1].sum()),
        'conversion_without_visit_rows':int(counts[:,1,0,:].sum()),
        'contingency':[{**dict(zip(BINARY,map(int,idx))), 'rows':int(counts[idx])}
            for idx in np.ndindex(counts.shape)],
        'features':{name:{'min':float(mins[i]),'max':float(maxs[i]),
            'mean':float(sums[i]/n),'sd':float(np.sqrt(max(0,sums2[i]/n-(sums[i]/n)**2))),
            'distinct_values':len(categorical[name]) if name in categorical else None}
            for i,name in enumerate(FEATURES)},
        'identifier_columns':[], 'event_time_columns':[], 'release_weight_columns':[],
        'native_outcome_observation_indicator':False,
        'identity_note':'No user/campaign key is released; one row cannot be independently verified as one unique physical user. No deduplication is performed.',
        'scope':'Full-file schema and descriptive census only; no fitted effects, mask-study results, or causal conclusions.',
        'elapsed_seconds':time.monotonic()-start}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data');p.add_argument('--output',required=True)
    args=p.parse_args(); result=audit(args.data)
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['rows','missing_cells','binary_one_counts','control_exposed_rows','conversion_without_visit_rows','elapsed_seconds']},indent=2))
