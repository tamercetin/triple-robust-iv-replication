"""Independent finite-support enumeration of the application-stage formulas."""
from pathlib import Path
from itertools import product
import json
import numpy as np
from mask_inference import mask_inference,reference_moment,affine_set

def validate():
    # Constant individual effect 1; release keeps high outcomes twice as often.
    z=np.array([0.,0.,1.,1.]);eps=np.array([-1.,1.,-1.,1.]);y_source=z+eps
    source=np.full(4,.25);w=np.where(y_source==2,1.,.5);release=source*w/(source@w)
    def ratio(prob):
        a=z-prob@z
        return float(np.sum(prob*a*y_source)/np.sum(prob*a*z))
    source_root=ratio(source);release_root=ratio(release)
    rebalanced=release*np.where(z==1,.5/(release@z),.5/(1-release@z))
    assert np.isclose(source_root,1) and np.isclose(release_root,4/3)
    assert np.isclose(ratio(rebalanced),4/3)
    # Independent exhaustive evaluation masks on five fixed released records.
    a=np.array([.8,-.3,1.1,-.7,.4]);d=np.array([1,0,1,1,0.])
    hy=np.array([.1,.2,.15,.05,.25]);hd=np.array([.1,.1,.2,.2,.1])
    q=np.array([.2,.4,.6,.3,.5]);y=np.array([0.,1.,1.,0.,1.])
    p=np.array([.1,.35,.7,.5,1.]);n=len(a)
    target=reference_moment(a,d,hy,hd,y)
    e=a*(y-q);true_var=float(np.sum((1-p)/p*e**2)/n**2)
    pmass=0.;mean=0.;second=0.;vhat=0.;bernstein_noncover=0.;max_mask_error=0.
    for mask in product([0,1],repeat=n):
        s=np.array(mask);prob=float(np.prod(np.where(s==1,p,1-p)))
        if prob==0:continue
        yo=np.where(s==1,y,np.nan);r=mask_inference(a,d,hy,hd,q,s,yo,p)
        altered=yo.copy();altered[s==0]=123456.
        ra=mask_inference(a,d,hy,hd,q,s,altered,p)
        max_mask_error=max(max_mask_error,abs(r['intercept']-ra['intercept']))
        pmass+=prob;mean+=prob*r['intercept'];second+=prob*r['intercept']**2
        vhat+=prob*r['mask_variance_hat']
        bernstein_noncover+=prob*(abs(r['intercept']-target['intercept'])>r['bernstein_radius']+1e-14)
    err_mean=abs(mean-target['intercept']);err_var=abs(second-mean**2-true_var)
    err_vhat=abs(vhat-true_var)
    assert abs(pmass-1)<1e-12 and max(err_mean,err_var,err_vhat,max_mask_error)<1e-12
    assert bernstein_noncover<=.05+1e-12
    all_observed=mask_inference(a,d,hy,hd,q,np.ones(n),y,np.ones(n))
    assert all_observed['bernstein_radius']==0
    assert affine_set(0,0,1)['kind']=='all'
    assert affine_set(2,0,1)['kind']=='empty'
    assert affine_set(2,1,1)['kind']=='interval'
    # Original table: a one-coefficient Wald statistic cannot equal 101.32
    # even allowing ordinary rounding to 3 decimals in coefficient and SE.
    wald=(.019/.003)**2
    rounding_range=[(.0185/.0035)**2,(.0195/.0025)**2]
    assert rounding_range[1]<101.320
    return {'source_causal_effect':source_root,'release_moment_root':release_root,
      'arm_rebalanced_release_root':ratio(rebalanced),
      'mask_enumeration_mean_error':err_mean,'mask_enumeration_variance_error':err_var,
      'unbiased_mask_variance_estimator_error':err_vhat,
      'unobserved_Y_invariance_error':max_mask_error,
      'bernstein_noncoverage_probability_fixture':bernstein_noncover,
      'p_equal_one_zero_radius':True,'zero_slope_geometry_checked':True,
      'original_reported_first_stage_wald_from_printed_numbers':wald,
      'three_decimal_rounding_wald_range':rounding_range,
      'original_F_reported':101.320,
      'scope':'Exact enumeration and algebra checks; not empirical performance or a Criteo masking experiment.'}

if __name__=='__main__':
    result=validate();out=Path(__file__).with_name('validation_results.json')
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
