"""Paired B=16 audit of GOOD-D and an independently fitted graph-wise control."""
import argparse
import csv
import gzip
import hashlib
import json
import time
import sys
from pathlib import Path

import numpy as np
import torch
from goodd_train import HERE, ROOT, HCL, PackedGraphs, load_split, node_loss, setup
from run import PAIRS, REPEATS, auc, draw, graph_score, kernels, threshold

ARMS = ("id", "id2", "ood")


def descriptors(ds, ids):
    """FP64 pooled descriptors, with integer aggregations on freshly collated edges."""
    assignment, edges = ds.collate(ids, need_features=False)
    n = torch.bincount(assignment, minlength=len(ids))
    d = torch.bincount(edges[0], minlength=len(assignment))
    def sums(values):
        return n.new_zeros(len(n)).index_add_(0, assignment, values).double()
    count = n.double()
    return torch.stack([count.log(), sums(d)/count, sums(d.square())/count,
                        sums((d == 1).long())/count], dim=1)


def direct_control(ds, panel, mean, scale):
    scores = []
    for rows in np.array_split(panel, max(1, (len(panel)+23)//24)):
        f = descriptors(ds, rows.ravel()).reshape(len(rows), rows.shape[1], -1)
        scores.append(((f[:,0]-mean)/scale).square().sum(dim=1).cpu().numpy())
    return np.concatenate(scores)


@torch.no_grad()
def audit(ck_path, output, device):
    start = time.monotonic()
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    pair, seed = ck["pair"], ck["seed"]
    setup(seed)
    roles, graphs = load_split(pair, seed)
    assert roles["train"] == ck["train_ids"]
    ids = list(graphs)
    by_id = {g:i for i,g in enumerate(ids)}
    roles = {k:np.array([by_id[g] for g in v]) for k,v in roles.items()}
    ds = PackedGraphs(list(graphs.values()),device)
    net = HCL(16,5,ck["feat_dim"],32).to(device).eval()
    net.load_state_dict(ck["model"])
    protos = {k:v.to(device) for k,v in ck["cluster"].items()}
    mu,sd = np.array(ck["avg"]),np.array(ck["std"])
    gf_all, gs_all, proto_all, node_all = [], [], [], []
    for i in range(0,len(ids),24):
        ix = np.arange(i,min(i+24,len(ids)))
        inputs = ds.collate(ix)
        b,gf,gs,nf,ns = net(*inputs)
        for acc,val in ((gf_all,gf),(gs_all,gs),(proto_all,net.scoring_b(b,protos)),
                        (node_all,node_loss(nf,ns,inputs[3]))):
            acc.append(val.cpu().numpy().astype(float))
    gf,gs,proto,node = map(np.concatenate,(gf_all,gs_all,proto_all,node_all))
    gf /= np.linalg.norm(gf,axis=1,keepdims=True)
    gs /= np.linalg.norm(gs,axis=1,keepdims=True)
    static = (proto-mu[0])/sd[0]+(node-mu[2])/sd[2]
    train = roles["train"]
    trf = descriptors(ds,train)
    mean, scale = trf.mean(dim=0), trf.std(dim=0,unbiased=False)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)

    cal, cp = roles["calibration"],roles["cal_peers"]
    target = np.r_[roles["test_ID"],roles["test_OOD"]]
    y = np.r_[np.zeros(len(roles["test_ID"]),int),np.ones(len(roles["test_OOD"]),int)]
    id_pool,od_pool = roles["test_ID_peers"],roles["test_OOD_peers"]
    pool = np.r_[id_pool,od_pool]
    rng = np.random.default_rng([seed,["-".join(p) for p in PAIRS].index(pair),16])
    assert np.array_equal(rng.choice(train,15,replace=False),roles["frozen_B16"])
    calpeers = draw(rng,len(cal),len(cp),15)
    cal_g = graph_score(*kernels(gf,gs,cal,cp),calpeers)
    cal_full = static[cal]+(cal_g-mu[1])/sd[1]
    cal_ctrl = direct_control(ds,np.c_[cal,cp[calpeers]],mean,scale)
    cutoff = float(threshold(cal_full))
    control_cutoff = float(threshold(cal_ctrl))
    tk = kernels(gf,gs,target,pool)
    output.mkdir(parents=True,exist_ok=True)
    tag = f"{pair}-{seed}"
    with (output/f"{tag}.calibration.csv").open("w",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["graph","goodd_score","control_score"])
        w.writerows((ids[g],s,c) for g,s,c in zip(cal,cal_full,cal_ctrl))
    witnesses = []
    panels, comps, scores, control = [], [], [], []
    verify_indices = [0,np.sum(y==0)-1,np.sum(y==0),len(y)-1]
    for rep in range(REPEATS):
        arm_idx = []
        for count in (0,0,7,15,15):
            left = draw(rng,len(target),len(id_pool),15-count)
            right = draw(rng,len(target),len(od_pool),count)+len(id_pool)
            arm_idx.append(np.c_[left,right])
        rep_panels, rep_comp, rep_scores, rep_ctrl = [],[],[],[]
        for arm,j in zip(ARMS,[0,1,3]):
            idx = arm_idx[j]
            peers = pool[idx]
            panel = np.c_[target,peers]
            component = graph_score(*tk,idx)
            full = static[target]+(component-mu[1])/sd[1]
            ctrl = direct_control(ds,panel,mean,scale)
            rep_panels.append(peers)
            rep_comp.append(component)
            rep_scores.append(full)
            rep_ctrl.append(ctrl)
            if rep in (0,REPEATS-1):
                for t in verify_indices:
                    data = ds.collate(panel[t])
                    b,gf_,gs_,nf,ns = net(*data)
                    direct = np.array([net.scoring_b(b,protos)[0].item(),
                                       net.calc_loss_g(gf_,gs_)[0].item(),
                                       net.calc_loss_n(nf,ns,data[3])[0].item()])
                    direct_full = float(np.sum((direct-mu)/sd))
                    witnesses.append(dict(arm=arm,repeat=rep,target=ids[target[t]],
                                          direct=direct_full,replay=full[t],cutoff=cutoff,
                                          flip_disagreement=bool((direct_full>cutoff)!=(full[t]>cutoff)),
                                          max_raw_component_error=float(np.abs(direct-[proto[target[t]],component[t],node[target[t]]]).max())))
        panels.append(rep_panels)
        comps.append(rep_comp)
        scores.append(rep_scores)
        control.append(rep_ctrl)
    scores,control = np.asarray(scores),np.asarray(control)
    assert np.isfinite(scores).all() and np.isfinite(control).all()
    np.savez_compressed(output/f"{tag}.raw.npz",graph_ids=np.array(ids),target=target,
                        labels=y,peers=np.array(panels,dtype=np.int32),arm=np.array(ARMS),
                        goodd_scores=scores,control_scores=control,graph_component=np.array(comps),
                        proto=proto,node=node,mean=mu,std=sd,cutoff=cutoff,control_cutoff=control_cutoff,
                        control_mean=mean.cpu().numpy(),control_scale=scale.cpu().numpy(),
                        cal=cal,cal_peers=cp[calpeers],cal_scores=cal_full,control_cal=cal_ctrl)
    def summarize(values,tau):
        base,redraw,ood = (v>tau for v in np.moveaxis(values,1,0))
        truth = y[None,:].astype(bool)
        return dict(pairs=int(base.size),source_flips=int((base!=ood).sum()),
                    redraw_flips=int((base!=redraw).sum()),
                    corrections=int(((base!=truth)&(ood==truth)).sum()),
                    introductions=int(((base==truth)&(ood!=truth)).sum()),
                    auc_base=float(np.mean([auc(y,t[0]) for t in values])),
                    auc_ood=float(np.mean([auc(y,t[2]) for t in values])),
                    max_source_abs_diff=float(np.abs(values[:,0]-values[:,2]).max()),
                    max_redraw_abs_diff=float(np.abs(values[:,0]-values[:,1]).max()))
    out = dict(pair=pair,seed=seed,epochs=ck["epochs"],clusters=ck["clusters"],alpha=ck["alpha"],
               training_seconds=ck["elapsed"],audit_seconds=time.monotonic()-start,gpu=ck["gpu"],
               goodd_cutoff=cutoff,control_cutoff=control_cutoff,goodd=summarize(scores,cutoff),
               control=summarize(control,control_cutoff),literal_checks=len(witnesses),
               literal_disagreements=sum(w["flip_disagreement"] for w in witnesses),
               literal_max_abs_error=max(abs(w["direct"]-w["replay"]) for w in witnesses),
               checkpoint_sha256=hashlib.sha256(ck_path.read_bytes()).hexdigest(),
               split_sha256=hashlib.sha256((ROOT/"results/splits.csv").read_bytes()).hexdigest())
    with (output/f"{tag}.literal.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,witnesses[0]);w.writeheader();w.writerows(witnesses)
    with (output/f"{tag}.summary.json").open("w") as f:
        json.dump(out,f,indent=2);f.write("\n")
    print(json.dumps(out),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,default=HERE/"audit")
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    audit(a.checkpoint,a.out,a.device)
