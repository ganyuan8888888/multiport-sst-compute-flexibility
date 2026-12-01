"""Account for the fast control work needed to choose the waveforms reported in R5."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from inputs import OUT
from r5_native_request_controls import NATIVE
from requalified_normal import fast


def run(tag,ledger="r5_coupled"):
    schedule=dict(NATIVE,M4=tag)
    daily=pd.read_csv(OUT/(ledger+'_clocks.csv'))
    if not daily.groupby('method').size().reindex(schedule).eq(3).all():
        raise ValueError('Three complete daily controls per policy are required')
    measured=[]
    with TemporaryDirectory(dir=OUT) as scratch:
        prefix=Path(scratch).relative_to(OUT).as_posix()+'/clock'
        methods=list(schedule)
        for rep in range(3):
            for m in methods[rep:]+methods[:rep]:
                tag=schedule[m]
                timing={}
                score=fast(m,tag,output_prefix=prefix,remeasure=True,clock=timing,use_held_design=True)
                observed=300.*sum(score['band_'+k+'_kW2'] for k in ('low','mid','high'))
                issued=pd.read_csv(OUT/f'r5_coupled_fast_{tag}.csv').iloc[0].metric_10
                if not np.isclose(observed,issued,rtol=1.e-8,atol=1.e-10):
                    raise ArithmeticError('Timed waveform differs from the reported controller')
                rprefix='r5_causal_inference' if m=='M4' else 'inference'
                from r5_causal_bank_control import SIZED,VARIANTS,pool_policy
                if m=='M4':
                    key=next((k for k in SIZED if VARIANTS[k]==tag),None)
                    if key is not None:rprefix='r5_active_'+pool_policy(key)
                router=pd.read_csv(OUT/(rprefix+'_router_clock.csv')).iloc[0]
                if router.requests!=303792:
                    raise ArithmeticError('Different service cohort in router timing')
                measured.append(dict(method=m,schedule=tag,repeat=rep,**timing,
                    router_decisions=int(router.requests),router_wall_s=router.router_wall_s))
                print(rep,m,round(timing['fast_design_s'],3),round(timing['fast_check_s'],3),flush=True)
    phases=daily.merge(pd.DataFrame(measured),on=['method','repeat','schedule'],validate='one_to_one')
    phases['complete_optimization_s']=phases.optimization_s+phases.fast_design_s
    phases['including_router_s']=phases.complete_optimization_s+phases.router_wall_s
    phases.to_csv(OUT/(ledger+'_complete_clocks.csv'),index=False)


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('--m4',default='M4RoutedRegulatedGrid')
    cli.add_argument('--prefix',default='r5_coupled');args=cli.parse_args()
    with threadpool_limits(1):
        run(args.m4,args.prefix)
