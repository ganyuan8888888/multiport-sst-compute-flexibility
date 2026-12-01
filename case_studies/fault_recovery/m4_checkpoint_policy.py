"""Nominal durable-work targets and M4 precommitted queue weights."""

def reservations(hist,slot,port):
    # Backward from the promised durable state at the end of the contingency
    # window. All three contingencies can be issued before the port is known.
    jobs,writes,ledger=hist
    start=slot*300.;end=start+1800.
    targets={}
    for j in jobs:
        if j.port!=port:continue
        target,_=ledger.at(j.index,end)
        saved,_=ledger.at(j.index,start)
        if target>saved+1e-8:
            targets[j.index]=(target,min(end,(j.stop_slot+j.slack)*300.))
    action={}
    for w in writes:
        if w.job not in targets or not start<=w.ready<end:continue
        target,due=targets[w.job]
        if w.work>=target:
            action[w.job,w.checkpoint]=1.+min(3.,(end-start)/max(300.,due-w.ready))
    return action


def last_writes(history, slot, port):
    jobs, writes, ledger=history
    start=slot*300.
    end=start+1800.
    by_job={}
    for job in jobs:
        if job.port!=port:
            continue
        target=ledger.at(job.index,end)[0]
        if target>ledger.at(job.index,start)[0]+1e-8:
            by_job[job.index]=target
    mandatory={}
    for write in writes:
        if write.job in by_job and write.work>=by_job[write.job] and write.job not in mandatory:
            mandatory[write.job]=write
    if by_job.keys()!=mandatory.keys():
        raise ArithmeticError("Missing target checkpoint")
    return list(mandatory.values())


def priority_plan(history,slot,port,share):
    if share==0:return reservations(history,slot,port)
    # The published schedules include immutable gang placement and write sizes.
    # Reserve a fraction of the physical queue for durable writes due by the
    # recovery deadline. Split priority per job among its physical shards.
    writes=last_writes(history,slot,port)
    plan={}
    quota=share/(1.-share)
    for w in writes:
        plan[w.job,w.checkpoint]=1.+quota/len(w.shards)
    return plan


def issued_reservations(history, slot, port):
    return priority_plan(history,slot,port,15./16.)
