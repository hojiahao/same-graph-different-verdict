"""Post hoc literal checks at each calibration cutoff and near test decisions."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from goodd_train import HERE, HCL, PackedGraphs, load_split, setup
from run import threshold


@torch.no_grad()
def check(seed):
    setup(seed)
    for checkpoint in sorted((HERE / "runs").glob(f"*-{seed}.pt")):
        ck = torch.load(checkpoint,map_location="cpu",weights_only=True)
        name = checkpoint.stem
        _,graphs = load_split(ck["pair"],seed)
        ds = PackedGraphs(list(graphs.values()),"cuda")
        net = HCL(16,5,ck["feat_dim"],32).cuda().eval()
        net.load_state_dict(ck["model"])
        protos = {k:v.cuda() for k,v in ck["cluster"].items()}
        mean,std = np.array(ck["avg"]),np.array(ck["std"])
        def score(ids):
            data = ds.collate(ids)
            b,gf,gs,nf,ns = net(*data)
            vals = [net.scoring_b(b,protos)[0].item(),net.calc_loss_g(gf,gs)[0].item(),
                    net.calc_loss_n(nf,ns,data[3])[0].item()]
            return float(np.sum((vals-mean)/std))
        with np.load(HERE/"audit"/f"{name}.raw.npz",allow_pickle=False) as a:
            assert list(a["graph_ids"]) == list(graphs)
            panels = np.c_[a["cal"],a["cal_peers"]]
            cal = np.array([score(p) for p in panels])
            direct_tau = float(threshold(cal))
            tau = float(a["cutoff"])
            rows = []
            for i,(direct,cached) in enumerate(zip(cal,a["cal_scores"])):
                rows.append(["calibration",-1,"id",list(graphs)[panels[i,0]],-1,cached,direct,
                             tau,direct_tau,int((direct>direct_tau)!=(cached>tau))])
            near = np.argwhere(np.abs(a["goodd_scores"] - tau) < 1e-3)
            for rep,arm,t in near:
                target = a["target"][t]
                peers = a["peers"][rep,arm,t]
                direct = score(np.r_[target,peers])
                cached = a["goodd_scores"][rep,arm,t]
                rows.append(["test",rep,a["arm"][arm],list(graphs)[target],t,cached,direct,
                             tau,direct_tau,int((direct>direct_tau)!=(cached>tau))])
        with (HERE/"audit"/f"{name}.cutoff.csv").open("w",newline="") as stream:
            w=csv.writer(stream)
            w.writerow(["type","repeat","arm","graph","target_index","replay","literal",
                        "replay_cutoff","literal_cutoff","decision_disagreement"])
            w.writerows(rows)
        print(name,len(panels),len(near),direct_tau-tau,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed",type=int)
    check(parser.parse_args().seed)
