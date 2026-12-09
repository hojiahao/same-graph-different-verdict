"""Replay identical probes with clean and OOD-burst FIFO histories on frozen H200 exports."""
import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FULL = HERE.parent / 'full'
REPLACEMENTS = HERE.parent / 'followup/results/replacements'
sys.path.insert(0, str(ROOT / 'src'))
from run import PAIRS, SEEDS, TEMPERATURE, kernels, save_csv

SLOTS = 15
STEPS = 2*SLOTS+1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict(row, col, diag, static, mu, sd, panels):
    """Rows index targets and columns index candidate peers. Panels are [repeat,target,slot]."""
    target_axis = np.arange(len(diag))[None,:,None]
    terms = [np.log(k[target_axis,panels].sum(axis=-1)) for k in (row,col)]
    return static + (.5*(terms[0]+terms[1])-diag-mu)/sd


def replay(stem, roles):
    export_path = FULL/'exports'/(stem+'.npz')
    replacement_path = REPLACEMENTS/(stem+'.npz')
    archived_path = FULL/'replay'/(stem+'-B16-scores.csv.gz')
    with np.load(export_path) as export, np.load(replacement_path) as raw:
        bank_ids = roles['frozen_B16']
        assert set(bank_ids).issubset(roles['train'])
        gids = list(export['graph_ids'])
        target_ids = raw['target_ids']
        assert target_ids.tolist() == roles['test_ID'] + roles['test_OOD']
        labels = raw['label']
        peer_ids = np.concatenate((bank_ids,raw['pool_ids']))
        assert len(set(peer_ids))==len(peer_ids) and set(target_ids).isdisjoint(peer_ids)
        indices = {g:i for i,g in enumerate(gids)}
        targets = [indices[g] for g in target_ids]
        pool = [indices[g] for g in peer_ids]
        a,b = [export[k].astype(float) for k in ('g_f','g_s')]
        a /= np.linalg.norm(a,axis=1,keepdims=True)
        b /= np.linalg.norm(b,axis=1,keepdims=True)
        row,col,diag = kernels(a,b,targets,pool)
        st,mu,sd = export['static_score'][targets],float(export['g_mean']),float(export['g_std'])
        normal, current = np.split(raw['id_panels'] + SLOTS,2,axis=-1)
        burst = raw['ood_panels'] + SLOTS
        cutoff = float(raw['cutoff'])
        expected = raw['scores'][:,-1]
        clean_end = raw['scores'][:,0,0]
    initial = np.broadcast_to(np.arange(SLOTS),current.shape)
    anchors = predict(row,col,diag,st,mu,sd,initial)
    live = predict(row,col,diag,st,mu,sd,current)
    with gzip.open(archived_path,'rt',newline='') as f:
        first = [r for r in csv.DictReader(f) if r['repeat']=='0']
    assert [r['graph'] for r in first]==target_ids.tolist()
    fixed_cutoff = float(first[0]['frozen_threshold'])
    expected_fixed = np.array([float(r['frozen_full']) for r in first])
    np.testing.assert_allclose(anchors,np.broadcast_to(expected_fixed,anchors.shape),rtol=0,atol=1e-10)
    assert cutoff == float(first[0]['threshold'])
    scores, controls = [], []
    direct_error, direct_n = 0., 0
    for history in (normal,burst):
        # Evaluate both stateless controls on each branch using the identical probe and companions.
        controls.append(np.stack([predict(row,col,diag,st,mu,sd,initial),predict(row,col,diag,st,mu,sd,current)]))
        sequence = np.concatenate((initial,history,current),axis=-1)
        trajectory = np.stack([predict(row,col,diag,st,mu,sd,sequence[:,:,step:step+SLOTS])
                               for step in range(STEPS)])
        # Independent deque: score before admitting the next graph, with fresh dot products.
        for rep in (0,len(current)-1):
            for j in (0,len(targets)-1):
                t = targets[j]
                queue = deque(pool[i] for i in initial[rep,j])
                for step, expected_score in enumerate(trajectory[:,rep,j]):
                    peers = list(queue)
                    l = np.log(np.exp((b[peers]@a[t])/TEMPERATURE).sum())
                    r = np.log(np.exp((a[peers]@b[t])/TEMPERATURE).sum())
                    score = st[j] + (.5*(l+r) - np.dot(a[t],b[t])/TEMPERATURE - mu)/sd
                    direct_error=max(direct_error,abs(score-expected_score))
                    assert abs(score-expected_score)<1e-10 and (score>cutoff)==(expected_score>cutoff)
                    direct_n += 1
                    if step < STEPS-1:
                        queue.popleft()
                        queue.append(pool[sequence[rep,j,step+SLOTS]])
        scores.append(trajectory)
    clean,stress = scores
    control_limits = np.array([fixed_cutoff,cutoff])[:,None,None]
    control_mismatches = np.sum((controls[0]>control_limits)!=(controls[1]>control_limits),axis=(1,2))
    np.testing.assert_array_equal(controls[0],controls[1])
    for x,y in ((clean[0],anchors),(stress[0],anchors),(clean[-1],live),(stress[-1],live)):
        np.testing.assert_array_equal(x,y)
    for x,y in ((clean[SLOTS],clean_end),(stress[SLOTS],expected[:,1]),(live,expected[:,0])):
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(x>cutoff,y>cutoff)
    flags = np.array(scores)>cutoff
    different = flags[0]!=flags[1]
    # Last mismatching recovery step plus one. -1 is ineligible.
    washout = different[SLOTS:]
    delay = np.max(np.where(washout,np.arange(SLOTS+1)[:,None,None]+1,0),axis=0)
    delay = np.where(different[SLOTS],delay,-1)
    missed = labels & flags[0,SLOTS] & ~flags[1,SLOTS]
    future_stress, future_clean = flags[1,SLOTS+1:],flags[0,SLOTS+1:]
    first_alarm = np.where(future_stress.any(axis=0),future_stress.argmax(axis=0)+1,-2)
    first_alarm = np.where(missed,first_alarm,-1)
    clean_loses = missed & (~future_clean).any(axis=0)
    out = HERE/'raw'/(stem+'.npz')
    np.savez_compressed(out, target_ids=target_ids,label=labels,peer_ids=peer_ids,initial_ids=initial[0,0],
                        normal_indices=normal,burst_indices=burst,current_and_recovery_indices=current,
                        memory_scores=np.array(scores),fixed_scores=anchors,live_scores=live,cutoff=cutoff,
                        fixed_cutoff=fixed_cutoff,control_mismatches=control_mismatches,recovery_delay=delay,first_stress_alarm=first_alarm,
                        clean_alarm_lost=clean_loses)
    checks=dict(model=stem,export_sha256=digest(export_path),panels_sha256=digest(replacement_path),
                replay_sha256=digest(archived_path),independent_deque_checks=direct_n,max_deque_error=direct_error,
                archived_start_end_max_error=max(np.max(abs(anchors-expected_fixed)),np.max(abs(clean[SLOTS]-clean_end)),
                                                 np.max(abs(stress[SLOTS]-expected[:,1])),np.max(abs(live-expected[:,0]))),
                fixed_history_mismatches=int(control_mismatches[0]),live_history_mismatches=int(control_mismatches[1]),
                paired_control_max_error=float(abs(controls[0]-controls[1]).max()),start_end_decision_mismatches=0)
    return out, checks


def interval(by_graph):
    rng=np.random.default_rng(824109)
    resampled=np.zeros((5000,2),dtype=np.int64)
    for label in (0,1):
        a=np.array([v for (y,g),v in sorted(by_graph.items()) if y==label])
        for i in range(0,len(resampled),100):
            resampled[i:i+100]+=a[rng.integers(len(a),size=(100,len(a)))].sum(axis=1)
    return np.quantile(100*resampled[:,1]/resampled[:,0],[.025,.975])


def summarize(paths):
    traces, delays, primary, target_rows, controls = [],[],[],[],[]
    for pair_tuple in PAIRS:
        pair='-'.join(pair_tuple)
        for selector in (*SEEDS,'pooled'):
            totals=defaultdict(lambda:np.zeros(12))
            recovery, alarm, clean_lost=[],[],0
            control_counts=np.zeros((2,5),dtype=np.int64)
            by_graph=defaultdict(lambda:np.zeros(2,np.int64))
            for seed in SEEDS if selector=='pooled' else [selector]:
                with np.load(paths[pair,seed]) as raw:
                    labels=raw['label']
                    cutoff=raw['cutoff']
                    for i,(name,limit) in enumerate([('fixed_scores','fixed_cutoff'),('live_scores','cutoff')]):
                        alarms=raw[name]>raw[limit]
                        control_counts[i]+=[alarms[:,~labels].size,alarms[:,~labels].sum(),
                                            alarms[:,labels].size,alarms[:,labels].sum(),raw['control_mismatches'][i]]
                    a,b=raw['memory_scores']
                    f,g=a>cutoff,b>cutoff
                    change=f!=g
                    n=change[0].size
                    for step in range(STEPS):
                        delta=b[step]-a[step]
                        totals[step]+=[n,change[step].sum(),(change[step]&(f[step]==labels)).sum(),
                                       (change[step]&(g[step]==labels)).sum(),delta.sum(),abs(delta).sum(),
                                       f[step,:,~labels].sum(),g[step,:,~labels].sum(),f[step,:,labels].sum(),
                                       g[step,:,labels].sum(), f[step,:,~labels].size,f[step,:,labels].size]
                    for j, gid in enumerate(raw['target_ids']):
                        k=int(labels[j]),str(gid)
                        vals=[a.shape[1],change[SLOTS,:,j].sum()]
                        by_graph[k]+=vals
                        if selector!='pooled':
                            target_rows.append(dict(pair=pair,seed=seed,label=k[0],target=k[1],panels=vals[0],changed=vals[1]))
                    d=raw['recovery_delay']
                    recovery.extend(d[d>=0].tolist())
                    alarm.extend(raw['first_stress_alarm'][raw['first_stress_alarm']!=-1].tolist())
                    clean_lost+=raw['clean_alarm_lost'].sum()
            for i,method in enumerate(('fixed','live')):
                n_id,fp,n_ood,tp,mismatch=control_counts[i]
                controls.append(dict(pair=pair,seed=selector,method=method,panels_per_step=n_id+n_ood,
                                     history_disagreements_per_step=mismatch,false_positive=fp,correct_alarms=tp,
                                     id_panels=n_id,ood_panels=n_ood,FPR_pct=100*fp/n_id,recall_pct=100*tp/n_ood))
            for step,z in totals.items():
                n,x,new,corrected,delta,abs_delta,clean_fp,stress_fp,clean_tp,stress_tp,n_id,n_ood=z
                assert x==new+corrected
                traces.append(dict(pair=pair,seed=selector,step=step,panels=int(n),memory_disagreements=int(x),
                                   changed_pct=100*x/n,new_errors=int(new),corrections=int(corrected),
                                   signed_score_change=delta/n,absolute_score_change=abs_delta/n,
                                   clean_FPR_pct=100*clean_fp/n_id,stress_FPR_pct=100*stress_fp/n_id,
                                   clean_recall_pct=100*clean_tp/n_ood,stress_recall_pct=100*stress_tp/n_ood,
                                   fixed_history_disagreements=control_counts[0,-1],live_history_disagreements=control_counts[1,-1]))
            n,x=totals[SLOTS][:2]
            lo,hi=interval(by_graph)
            primary.append(dict(pair=pair,seed=selector,panels=int(n),changed=int(x),changed_pct=100*x/n,
                                lo95=lo,hi95=hi,unique_targets=len(by_graph)))
            detected=[v for v in alarm if v>0]
            delays.append(dict(pair=pair,seed=selector,discordant_at_15=len(recovery),
                               median_updates_to_sustained_agreement=np.median(recovery) if recovery else '',
                               mean_updates_to_sustained_agreement=np.mean(recovery) if recovery else '',
                               sustained_agreement_at_last_update=sum(v==15 for v in recovery),
                               OOD_missed_at_15=len(alarm),recovered_alarm=len(detected),censored_15=alarm.count(-2),
                               median_first_alarm_if_detected=np.median(detected) if detected else '',
                               mean_first_alarm_if_detected=np.mean(detected) if detected else '',
                               clean_alarm_lost_during_recovery=int(clean_lost)))
    for stem, rows in [('trajectory',traces),('delays',delays),('primary',primary),('by-target',target_rows),('controls',controls)]:
        save_csv(HERE/(stem+'.csv'),rows)


def main():
    (HERE/'raw').mkdir(exist_ok=True)
    manifest=defaultdict(lambda:defaultdict(list))
    with (ROOT/'results/splits.csv').open() as f:
        for r in csv.DictReader(f):
            manifest[r['pair'],int(r['seed'])][r['role']].append(r['graph'])
    paths,checks={},[]
    for p in PAIRS:
        pair='-'.join(p)
        for seed in SEEDS:
            out,check=replay(f'{pair}-{seed}',manifest[pair,seed])
            paths[pair,seed]=out
            checks.append(check)
    summarize(paths)
    (HERE/'verification.json').write_text(json.dumps(dict(numpy=np.__version__,model_checks=checks,
          split_sha256=digest(ROOT/'results/splits.csv'),protocol_sha256=digest(HERE/'PROTOCOL.md'),
          axes=['clean or stress','step before next update','repeat','target'],
          control_axes=['repeat','target'],delay_codes={'-1':'ineligible','-2':'censored at 15'}),indent=2)+'\n')


if __name__=='__main__':
    main()
