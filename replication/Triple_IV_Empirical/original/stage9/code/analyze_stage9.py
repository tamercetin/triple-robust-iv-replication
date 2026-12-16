from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[2];O=R/'stage9/results'
protocol=json.loads((R/'stage9/protocols/protocol.json').read_text());out={}
for kind,nrow in [('rich',120000),('frontier',96000)]:
    paths=sorted((O/kind).glob('*.csv.gz'))
    d=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True) if paths else pd.read_csv(O/(kind+'_replications.csv.gz'),low_memory=False)
    assert len(d)==nrow and not d.duplicated(['cell_id','rep','method']).any(),(kind,len(d))
    assert (O/kind/'execution.json').exists()
    d['empty']=d.set_json.eq('[]').astype(int)
    d['bounded_width']=d.set_json.map(lambda s:sum(max(0.,min(1.5,hi)-max(-1.5,lo)) for lo,hi in json.loads(s)))
    d['full_theta']=d.set_json.map(lambda s:int(any(lo<=-1.5 and hi>=1.5 for lo,hi in json.loads(s))))
    d.to_csv(O/(kind+'_replications.csv.gz'),index=False,compression='gzip')
    agg=d.groupby(['cell_id','method']).agg(reps=('cover','size'),coverage=('cover','mean'),failures=('failed','sum'),full_theta=('full_theta','mean'),mean_bounded_width=('bounded_width','mean'),median_finite_width=('finite_width','median'),mean_finite_width=('finite_width','mean'),new_labels=('new_labels','mean'),original_labels=('original_labels','mean'),empty=('empty','sum')).reset_index()
    agg['coverage_mcse']=np.sqrt(agg.coverage*(1-agg.coverage)/agg.reps);agg.to_csv(O/(kind+'_summary.csv'),index=False)
    if kind=='rich':
        paired=[]
        for a,b in [('audit_target_uniform','audit_zero_uniform'),('audit_target_uniform','audit_BIC_uniform'),('audit_target_adaptive','audit_target_uniform'),('audit_target_adaptive_finite','audit_target_uniform_finite'),('audit_target_adaptive_finite','observational_finite')]:
            for suffix in ['', '_compressed']:
                aa=d[d.method==a+suffix];bb=d[d.method==b+suffix];m=aa.merge(bb,on=['cell_id','rep'],suffixes=('_a','_b'))
                for ci,z in m.groupby('cell_id'):
                    dd=z.bounded_width_a-z.bounded_width_b;dl=z.new_labels_a-z.new_labels_b
                    ff=z[np.isfinite(z.finite_width_a)&np.isfinite(z.finite_width_b)]
                    fw=ff.finite_width_a-ff.finite_width_b
                    paired.append(dict(cell_id=ci,method_a=a+suffix,method_b=b+suffix,reps=len(z),bounded_width_difference=dd.mean(),difference_mcse=dd.std(ddof=1)/np.sqrt(len(z)),new_label_difference=dl.mean(),new_label_difference_mcse=dl.std(ddof=1)/np.sqrt(len(z)),finite_pairs=len(ff),finite_width_difference=fw.mean(),finite_difference_mcse=fw.std(ddof=1)/np.sqrt(len(ff)) if len(ff)>1 else np.nan))
        pd.DataFrame(paired).to_csv(O/'rich_paired.csv',index=False)
        d.groupby(['cell_id','method','selected_pair'],dropna=False).size().reset_index(name='count').to_csv(O/'selection_frequencies.csv',index=False)
        d.groupby(['cell_id','method','reason'],dropna=False).size().reset_index(name='count').to_csv(O/'failure_frequencies.csv',index=False)
    out[kind]=dict(independent_datasets=int(d[['cell_id','rep']].drop_duplicates().shape[0]),evaluations=len(d),sha256=hashlib.sha256((O/(kind+'_replications.csv.gz')).read_bytes()).hexdigest(),summary_rows=len(agg))
(O/'analysis_counts.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
