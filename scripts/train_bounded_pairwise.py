"""Relevance-trained bounded inputs encoded in a pristine three-layer MLP.

Only the small head is trained; clipping is cached offline. Two fixed ReLU
layers encode that same transform at inference, without custom loader fields.
"""
import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from harness.neural import MAX_WIDTH,ScoringNetwork,save_scorer
from harness.preprocessing import Standardizer
from scripts.baseline_utils import cache_split
from scripts.train_query_pairwise import train_query_model
from submission.pointwise_pairwise import _validate_dataset,_standardize_batches


def _check_standardizer(std,width):
    if (np.shape(std.mean)!=(width,) or np.shape(std.std)!=(width,)
            or not np.isfinite(std.mean).all() or not np.isfinite(std.std).all()
            or np.any(np.asarray(std.std)<=0)):
        raise ValueError('finite aligned affine statistics with positive scale required')


def embed_clipped_head(head,raw_standardizer,head_standardizer,*,clip=5.):
    """Fold a clipped-input single-hidden head into a staff three-hidden MLP.

    p=ReLU(z+c), q=ReLU(2c-p)=c-clip(z,-c,c).
    The head's affine preprocessing is folded into its first learned layer.
    """
    width=head.net[0].in_features
    if (not isfinite(clip) or clip<=0 or len(head.hidden_sizes)!=1 or width>MAX_WIDTH):
        raise ValueError('positive finite clip and a staff-sized single-hidden head required')
    _check_standardizer(raw_standardizer,width);_check_standardizer(head_standardizer,width)
    if any(not torch.isfinite(p).all() for p in head.parameters()):raise ValueError('finite head required')
    net=ScoringNetwork(width,[width,width,head.hidden_sizes[0]])
    with torch.no_grad():
        net.net[0].weight.copy_(torch.eye(width));net.net[0].bias.fill_(clip)
        net.net[2].weight.copy_(-torch.eye(width));net.net[2].bias.fill_(2*clip)
        W=head.net[0].weight.detach().double()/torch.from_numpy(np.asarray(head_standardizer.std,dtype=np.float64))
        offset=torch.from_numpy(clip-np.asarray(head_standardizer.mean,dtype=np.float64))
        net.net[4].weight.copy_(-W)
        net.net[4].bias.copy_(head.net[0].bias.detach().double()+W@offset)
        net.net[6].weight.copy_(head.net[2].weight);net.net[6].bias.copy_(head.net[2].bias)
    for layer in [net.net[0],net.net[2]]:
        for p in layer.parameters():p.requires_grad_(False)
    net.eval()
    raw=Standardizer(np.array(raw_standardizer.mean,copy=True),np.array(raw_standardizer.std,copy=True))
    return net,raw


def train_bounded_model(train,dev,*,clip=5.,**options):
    """Return (exported network, raw affine stats, history, (head, head stats))."""
    if not isfinite(clip) or clip<=0:raise ValueError('positive finite clip required')
    X,y,q=_validate_dataset(train,'train')
    if dev is not None:V,vy,vq=_validate_dataset(dev,'validation')
    if X.shape[1]>MAX_WIDTH:raise ValueError('feature width exceeds fixed-layer staff bound')
    raw=Standardizer().fit(X);_check_standardizer(raw,X.shape[1])
    TX=np.clip(_standardize_batches(raw,X),-clip,clip)
    validation=None if dev is None else (np.clip(_standardize_batches(raw,V),-clip,clip),vy,vq)
    head,hstd,history=train_query_model((TX,y,q),validation,**options)
    net,std=embed_clipped_head(head,raw,hstd,clip=clip)
    return net,std,history,(head,hstd)


def merge_bounded_models(parent_paths,*,weights=None):
    """Fixed convex combination sharing two identical clipping layers.

    Omitted weights preserve the original arithmetic-mean operation order.
    Coefficients are offline choices, never fitted to teacher score targets.
    """
    paths=list(parent_paths)
    if len(paths)<2:raise ValueError('at least two parents required')
    coefficients=None
    if weights is not None:
        coefficients=np.asarray(weights,dtype=np.float64)
        if (coefficients.shape!=(len(paths),) or not np.isfinite(coefficients).all()
                or np.any(coefficients<0) or not 0<float(coefficients.sum())<np.inf):
            raise ValueError('aligned finite nonnegative coefficients with positive sum required')
        coefficients=coefficients/coefficients.sum()
    nets=[];standards=[]
    for path in paths:
        blob=torch.load(path,weights_only=True,map_location='cpu');cfg=blob['config']
        net=ScoringNetwork(cfg['n_features'],cfg['hidden']);net.load_state_dict(blob['state_dict'],strict=True)
        if (len(net.hidden_sizes)!=3 or net.hidden_sizes[:2]!=[cfg['n_features']]*2
                or any(not torch.isfinite(p).all() for p in net.parameters())):
            raise ValueError('finite bounded-input three-hidden networks required')
        std=Standardizer.from_dict(blob['standardizer']);_check_standardizer(std,cfg['n_features'])
        nets.append(net);standards.append(std)
    reference=nets[0];width=sum(n.hidden_sizes[2] for n in nets)
    if width>MAX_WIDTH:raise ValueError('merged learned width exceeds staff bound')
    for net,std in zip(nets[1:],standards[1:]):
        if (not np.array_equal(std.mean,standards[0].mean) or not np.array_equal(std.std,standards[0].std)
                or any(not torch.equal(getattr(net.net[i],attr),getattr(reference.net[i],attr))
                       for i in [0,2] for attr in ['weight','bias'])):
            raise ValueError('parents must have identical raw scaling and fixed input maps')
    dimension=reference.net[0].in_features;merged=ScoringNetwork(dimension,[dimension,dimension,width])
    with torch.no_grad():
        for i in [0,2]:
            merged.net[i].weight.copy_(reference.net[i].weight);merged.net[i].bias.copy_(reference.net[i].bias)
        merged.net[4].weight.copy_(torch.cat([n.net[4].weight for n in nets],dim=0))
        merged.net[4].bias.copy_(torch.cat([n.net[4].bias for n in nets]))
        if coefficients is None:
            merged.net[6].weight.copy_(torch.cat([n.net[6].weight for n in nets],dim=1)/len(nets))
            merged.net[6].bias.copy_(torch.stack([n.net[6].bias for n in nets]).mean(dim=0))
        else:
            merged.net[6].weight.copy_(torch.cat([n.net[6].weight*float(w) for n,w in zip(nets,coefficients)],dim=1))
            merged.net[6].bias.copy_(torch.stack([n.net[6].bias*float(w) for n,w in zip(nets,coefficients)]).sum(dim=0))
    for i in [0,2]:
        for p in merged.net[i].parameters():p.requires_grad_(False)
    merged.eval()
    return merged,Standardizer(standards[0].mean.copy(),standards[0].std.copy())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default='configs/bounded_pairwise.json')
    ap.add_argument('--seed',type=int,default=0);ap.add_argument('--out',required=True)
    ap.add_argument('--merge-models',nargs='+',help='Export the fixed equal mean of already fitted bounded-input parents')
    args=ap.parse_args();torch.set_num_threads(1)
    if args.merge_models:
        net,std=merge_bounded_models(args.merge_models);out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
        save_scorer(str(out/'pairwise_model.pt'),net,std)
        receipt={'parents':[{'path':p,'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in args.merge_models],
                 'weights':[1/len(args.merge_models)]*len(args.merge_models),'hidden':net.hidden_sizes,'new_fits':0}
        (out/'merge.json').write_text(json.dumps(receipt,indent=2)+'\n');return
    cfg=json.loads(Path(args.config).read_text());base=json.loads((ROOT/cfg['base_protocol']).read_text())
    spec=json.loads((ROOT/base['data_config']).read_text());data={}
    for split in ['train','dev']:
        item=spec['data'][split]
        data[split]=cache_split(ROOT/item['path'],ROOT/spec['cache_dir']/split,n_features=item['features'],expected_rows=item['rows'],expected_sha256=item['sha256'])
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    net,std,hist,(head,hstd)=train_bounded_model(data['train'],data['dev'],seed=args.seed,clip=cfg['feature_clip'],
            metric_weight=.5,verbose=True,**base['pairwise']['common'])
    save_scorer(str(out/'pairwise_model.pt'),net,std);save_scorer(str(out/'head_model.pt'),head,hstd)
    (out/'history.json').write_text(json.dumps(hist,indent=2)+'\n')


if __name__=='__main__':main()
