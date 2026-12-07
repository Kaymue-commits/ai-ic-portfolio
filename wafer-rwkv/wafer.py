"""Train and replay a task-specific image classifier using an RWKV-style WKV readout."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
LABELS = ["NW", "NE", "SW", "SE"]
F32 = np.float32
SPLITS = {"train": (10000, 160), "validation": (20000, 32),
          "test": (30000, 64), "stress": (40000, 32)}


def make_group(seed, stress=False):
    """Four views of one background; the only changed feature is defect position."""
    rng = np.random.default_rng(seed)
    rr, cc = np.indices((32, 32))
    # Eight by eight die sites with scribe lanes on every fourth row/column.
    circle = (rr - 15.5)**2 + (cc - 15.5)**2 < 15.7**2
    field = rng.integers(52, 102, (8, 8)).repeat(4, 0).repeat(4, 1)
    field += rng.integers(-8, 9, (32, 32))
    base = np.where(circle, field, 13)
    base[(rr % 4 == 0) | (cc % 4 == 0)] = 19
    # Isolated bright pixels are distractors, distinct from the 3x3 defect.
    for _ in range(9):
        y, x = rng.integers(2, 30, 2)
        if circle[y, x]:
            base[y, x] = rng.integers(170, 240)
    a, b = [(1, 2), (2, 1), (2, 2), (1, 3), (3, 1), (2, 3), (3, 2), (3, 3)][rng.integers(8)]
    defect = rng.integers(145, 227) if not stress else rng.integers(80, 130)
    texture = rng.integers(-6, 7, size=(3, 3))
    pictures = []
    for row, col in [(a, b), (a, 7-b), (7-a, b), (7-a, 7-b)]:
        im = base.copy()
        im[4*row+1:4*row+4, 4*col+1:4*col+4] = defect + texture
        pictures.append(im.astype(np.uint8))
    return pictures


def dataset(split):
    offset, groups = SPLITS[split]
    images = [im for n in range(groups) for im in make_group(offset+n, split == "stress")]
    return np.stack(images), np.tile(np.arange(4), groups)


def features(images):
    # Per site, preserve every pixel, add summaries and the die-center coordinates.
    pix = images.reshape(-1, 8, 4, 8, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 16).astype(F32) / 128 - 0.65
    pos = np.indices((8, 8)).reshape(2,64).T.astype(F32)/3.5 - 1
    ins = pix.reshape(-1,64,4,4)[:,:,1:,1:].reshape(-1,64,9)
    summary = np.stack([ins.mean(2), ins.std(2), ins.max(2)], axis=2)
    return np.concatenate([pix, summary, np.broadcast_to(pos, (*pix.shape[:2], 2))], axis=2)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


class Model:
    def __init__(self, width=16, seed=13):
        rng = np.random.default_rng(seed)
        def weight(m,n):
            return (rng.normal(0, 1/np.sqrt(m), (m,n))).astype(F32)
        self.p = {"stem": weight(21,width), "b":np.zeros(width,F32),
                  "key":weight(width,width), "value":weight(width,width), "receptance":weight(width,width),
                  "mix_k":np.full(width,1.7,F32), "mix_v":np.full(width,1.7,F32), "mix_r":np.zeros(width,F32),
                  "decay":np.linspace(-5.0,-2.2,width,dtype=F32), "first":np.zeros(width,F32),
                  "classifier":weight(width,4),"bias":np.zeros(4,F32)}

    def forward(self, x, stream=False):
        p=self.p
        h=np.tanh(x@p["stem"]+p["b"])
        prev=np.concatenate([np.zeros_like(h[:,:1]),h[:,:-1]],axis=1)
        delta=h-prev
        mk,mv,mr=[sigmoid(p[n]) for n in ("mix_k","mix_v","mix_r")]
        hk=prev+mk*delta
        hv=prev+mv*delta
        hr=prev[:,-1]+mr*delta[:,-1]
        keys=hk@p["key"]
        values=hv@p["value"]
        gate=sigmoid(hr@p["receptance"])
        rate=np.exp(p["decay"])
        lag=np.arange(h.shape[1]-2,-2,-1,dtype=F32)[:,None]
        lag[-1]=0
        if stream:
            decay=np.exp(-rate); a=np.zeros_like(gate); b=np.zeros_like(gate)
            for j in range(keys.shape[1]-1):
                wk=np.exp(keys[:,j])
                a=decay*a+wk*values[:,j]
                b=decay*b+wk
            last=np.exp(keys[:,-1]+p["first"])
            wkv=(a+last*values[:,-1])/(b+last)
            return (gate*wkv)@p["classifier"]+p["bias"]
        score=keys-lag*rate
        score[:,-1]+=p["first"]
        w=np.exp(score-score.max(1,keepdims=True))
        w/=w.sum(1,keepdims=True)
        wkv=(w*values).sum(1)
        out=gate*wkv
        return out@p["classifier"]+p["bias"],(x,h,delta,hk,hv,hr,gate,rate,lag,w,values,wkv,out,mk,mv,mr)

    def backward(self, c, dlogit):
        x,h,delta,hk,hv,hr,gate,rate,lag,w,v,wkv,out,mk,mv,mr=c
        p=self.p
        def outer(a,b):
            return a.reshape(-1,a.shape[-1]).T @ b.reshape(-1,b.shape[-1])
        g={"classifier":out.T@dlogit, "bias":dlogit.sum(0)}
        dout=dlogit@p["classifier"].T
        dwkv=dout*gate
        dr=dout*wkv*gate*(1-gate)
        dv=w*dwkv[:,None]
        ds=w*(v-wkv[:,None])*dwkv[:,None]
        g.update({"first":ds[:,-1].sum(0),"decay":(-ds*lag*rate).sum((0,1)),
                  "key":outer(hk,ds),"value":outer(hv,dv),"receptance":hr.T@dr})
        dk=ds@p["key"].T
        dv=dv@p["value"].T
        dr=dr@p["receptance"].T
        g["mix_k"]=(dk*delta).sum((0,1))*mk*(1-mk)
        g["mix_v"]=(dv*delta).sum((0,1))*mv*(1-mv)
        g["mix_r"]=(dr*delta[:,-1]).sum(0)*mr*(1-mr)
        dh=dk*mk+dv*mv
        dh[:,:-1]+=dk[:,1:]*(1-mk)+dv[:,1:]*(1-mv)
        dh[:,-1]+=dr*mr
        dh[:,-2]+=dr*(1-mr)
        ds=dh*(1-h*h)
        g["stem"]=outer(x,ds)
        g["b"]=ds.sum((0,1))
        return g


def probs(logits):
    a=np.exp(logits-logits.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)


def predict(model,x):
    return np.vstack([probs(model.forward(x[i:i+32],stream=True)) for i in range(0,len(x),32)])


def train():
    model=Model()
    train_x,train_y=dataset("train"); train_x=features(train_x)
    vx,vy=dataset("validation"); vx=features(vx)
    rng=np.random.default_rng(133)
    m={k:np.zeros_like(v) for k,v in model.p.items()}
    vel={k:v.copy() for k,v in m.items()}
    step=0; best_loss=float("inf"); history=[]
    for epoch in range(24):
        batches=rng.permutation(len(train_x)).reshape(-1,32)
        for ids in batches:
            step+=1
            logits,cache=model.forward(train_x[ids])
            err=probs(logits)
            err[np.arange(len(ids)),train_y[ids]]-=1
            grads=model.backward(cache,err/len(ids))
            for k,g in grads.items():
                m[k]=0.9*m[k]+0.1*g
                vel[k]=0.999*vel[k]+0.001*g*g
                model.p[k]-=0.008*(m[k]/(1-0.9**step))/(np.sqrt(vel[k]/(1-0.999**step))+1e-8)
        vp=predict(model,vx)
        loss=float(-np.log(np.maximum(vp[np.arange(len(vy)),vy],1e-10)).mean())
        history.append({"epoch":epoch+1,"validation_loss":round(loss,7),
                        "accuracy":float((vp.argmax(1)==vy).mean())})
        if loss < best_loss:
            best_loss=loss
            best={k:v.copy() for k,v in model.p.items()}
    model.p=best
    np.savez_compressed(ROOT/"weights.npz",**best)
    (ROOT/"training.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    return model


def evaluate(model,split):
    images,y=dataset(split); x=features(images)
    p=predict(model,x); yh=p.argmax(1); hit=yh==y
    # A strong task-informed comparator: locate the largest mean die-interior intensity.
    sites=images.reshape(-1,8,4,8,4)[:,:,1:,:,1:].mean((2,4)).reshape(-1,64)
    brightest=sites.argmax(1)
    rule_y=2*(brightest//8>=4).astype(int)+(brightest%8>=4).astype(int)
    confusion=np.zeros((4,4),int)
    np.add.at(confusion,(y,yh),1)
    ex=ROOT/"examples"; ex.mkdir(exist_ok=True)
    rows=[]
    err_i=set(np.flatnonzero(~hit)[:2])
    for i in range(len(y)):
        name=f"{split}_{i//4:04d}_{LABELS[y[i]]}"
        img=""
        if i<4 or i in err_i:
            img=f"examples/{name}.png"
            Image.fromarray(images[i]).save(ROOT/img)
        rows.append(dict(sample_id=name,group_id=f"{split}_{i//4:04d}",target=LABELS[y[i]],prediction=LABELS[yh[i]],confidence=round(float(p[i].max()),7),
                         **{"p_"+label:round(float(v),7) for label,v in zip(LABELS,p[i])},image=img))
    fname="predictions.csv" if split=="test" else "stress_predictions.csv"
    with (ROOT/fname).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    err=float(np.abs(model.forward(x[:16])[0]-model.forward(x[:16],stream=True)).max())
    assert err<2e-4
    return dict(correct=int(hit.sum()),total=len(y),accuracy=float(hit.mean()),majority_accuracy=0.25,
                brightest_die_correct=int((rule_y==y).sum()),brightest_die_accuracy=float((rule_y==y).mean()),
                pairs_all_correct=int(hit.reshape(-1,4).all(1).sum()),groups_total=len(y)//4,
                confusion=confusion.tolist(),labels=LABELS,stream_vs_batch_logit_max_error=err)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train",action="store_true")
    cli.add_argument("--image",type=Path,help="Predict one 32x32 grayscale die map")
    opts=cli.parse_args()
    model=Model()
    if opts.train:
        model=train()
    else:
        with np.load(ROOT/"weights.npz",allow_pickle=False) as weights:
            model.p={k:weights[k] for k in weights}
    if opts.image:
        a=np.asarray(Image.open(opts.image).convert("L"))
        if a.shape!=(32,32):
            cli.error("Input must have size 32x32")
        p=predict(model,features(a[None]))[0]
        print(json.dumps(dict(zip(LABELS,map(float,p))),indent=2))
        return
    metrics=evaluate(model,"test")
    metrics.update(train_samples=640,validation_samples=128,parameters=sum(p.size for p in model.p.values()),
                   stress=evaluate(model,"stress"),weights_sha256=hashlib.sha256((ROOT/"weights.npz").read_bytes()).hexdigest())
    (ROOT/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metrics))


if __name__=="__main__":
    main()
