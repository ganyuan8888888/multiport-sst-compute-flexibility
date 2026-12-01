"""Evaluate feasible R5 tariff corrections under measured actuator and service limits."""
import argparse
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from commutation_losses import Curves
from dispatch import base
from inputs import OUT
from preventive_voltage_response import derive_floors
from r5_batch_bridge import dc_losses
from r5_causal_bank_control import planned_duty,UPDATE,VARIANTS,SIZED,pool_policy
from r5_request_load import metered_cases
from r5_routed_dispatch import standby,common_standing
from r5_secure_tariff import physical,grid_values,refine
from network import background


def run(modes,stamp,variant=None):
    tag='M4RoutedRegulatedGrid' if variant is None else VARIANTS[variant]
    with np.load(OUT/f'day_{tag}.npz') as packet:
        issue=dict(packet)
    _,ctx,_,active=base()
    observed=metered_cases()['routed'][0][:UPDATE]
    # Reconstruct the previously issued two-hour forecast. Future occupancy is
    # replaced by the forecast before any optimization or dispatch decision.
    training=issue['load']-.86*ctx['inference']*active*issue['inference_busy']
    forecast_duty=planned_duty(observed)
    if variant in SIZED:
        from r5_active_pool_trials import sized_case
        actual,_,participation=sized_case(pool_policy(variant))
        np.testing.assert_allclose(actual,issue['inference_busy'],rtol=0,atol=1.e-12)
        observed=actual[:UPDATE]
        forecast_duty=planned_duty(observed)*participation
    load=training+.86*ctx['inference']*active*forecast_duty
    curves=Curves()
    no_battery=load.sum(1)+dc_losses(load,curves)[0]+standby('M4',{})
    floors,_=derive_floors(issue,ctx['inference'])
    for mode in modes:
        trace=[];begin=perf_counter()
        measured=issue['load']
        if mode.startswith('block_'):
            from r5_block_tariff import run as blocks
            sized=mode.endswith('_sized')
            new_load=load
            if sized:
                from r5_active_pool_trials import sized_case
                actual,_,participation=sized_case()
                new_load=training+.86*ctx['inference']*active*planned_duty(observed)*participation
                measured=training+.86*ctx['inference']*active*actual
            branch=blocks(load,new_load,issue['battery'],issue['energy'],ctx,no_battery,floors,UPDATE,curves,
                          int(issue['node']),mode.split('_')[1],trace)
            b,e=branch if branch is not None else (issue['battery'],issue['energy'])
        else:
            b,e=refine(load,issue['battery'],issue['energy'],ctx,no_battery,floors,UPDATE,curves,int(issue['node']),mode,trace=trace)
        runtime=perf_counter()-begin
        # Off-policy diagnostic scoring uses the common reference for all methods.
        pred=physical(measured,b,e,ctx['price'],common_standing(),curves)
        v,err,q=grid_values(pred.grid,background(),int(issue['node']))
        fees=issue['fees'][1:3].sum()
        pd.DataFrame(trace).to_csv(OUT/f'r5_tariff_{stamp}_{mode}_steps.csv',index=False)
        np.savez_compressed(OUT/f'r5_tariff_{stamp}_{mode}_controls.npz',battery=b,energy=e)
        row=dict(schedule=tag,mode=mode,bill=pred.bill+fees,purchase=pred.purchase,release=pred.release,Q=q.max(),
                 v=v.min(),max_deviation_pct=100*err.max(),ramp=pred.ramp,max_current=pred.peak/.8,
                 decay=pred.decay.min(),max_junction=pred.temperature.max(),damage=pred.damage,
                 solve_s=runtime,accepted=sum(r['accepted'] for r in trace))
        pd.DataFrame([row]).to_csv(OUT/f'r5_tariff_{stamp}_{mode}_summary.csv',index=False)
        print(row,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--modes',nargs='+',choices=['cash','service','reconcile','block_cash','block_service','block_cash_sized','block_service_sized'],default=['cash','service'])
    cli.add_argument('--stamp',required=True)
    cli.add_argument('--variant',choices=VARIANTS)
    args=cli.parse_args()
    with threadpool_limits(1):run(args.modes,args.stamp,args.variant)
