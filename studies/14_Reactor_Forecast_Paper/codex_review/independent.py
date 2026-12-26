"""Independent EKF for offline simulator data. No Stage 5 filter imports."""
import csv
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
for name in ('stage4', 'stage3', 'stage2'):
    sys.path.insert(0, str(HERE.parent / name))
import plant4
from plant4 import s2

ORIGINS = np.arange(159, 310, 12)
SEEDS = range(1500000, 1500020)
D = 11

def traits(x, rod):
    return rod + x[..., 10], dict(f=np.exp(x[..., 8]), w=np.exp(x[..., 9]))

def transition(x, first, last):
    first, _ = traits(x, first)
    last, kwargs = traits(x, last)
    y = x.copy()
    y[..., :8] = s2.advance(x[..., :8] * s2.Z0, first, last, **kwargs) / s2.Z0
    return y

def observe(x, rod):
    rod, kwargs = traits(x, rod)
    return np.stack([s2.power(x[..., :8]*s2.Z0, rod, **kwargs), x[..., 7]*580], axis=-1)

def jacobian(fn, x, *u):
    eye = np.eye(D)*1e-5
    return ((fn(x[:,None]+eye, *(z[:,None] for z in u)) -
             fn(x[:,None]-eye, *(z[:,None] for z in u)))/2e-5).swapaxes(-1,-2)

def run(data, population, free_bias):
    pk = data['packets']['poor']
    start = ORIGINS - 159
    packet = pk[:,start[:,None]+np.arange(160)].reshape(-1,160,4)
    time = np.tile(ORIGINS, len(pk))
    src = packet[..., 3].astype(int)
    x = np.ones((len(src), D))
    x[:, 8:] = 0
    p0 = [.04]*6 + [.02,.003,.15,.06,1. if free_bias else 0.]
    q0 = [.00003]*6 + [.00003,.00002,0.,0.,.003 if free_bias else 0.]
    p = np.broadcast_to(np.diag(np.square(p0)),(len(src),D,D)).copy()
    q = np.diag(np.square(q0))
    r = np.diag([.31**2,.30**2])
    stamp = (time-159).copy()
    rod = packet[:,0,2].copy()
    last_used = np.full(len(src),-1)
    for k in range(160):
        new = (src[:,k]>=time-159)&(src[:,k]>last_used)
        gap = np.where(new,src[:,k]-stamp,0)
        drive = packet[:,k,2]
        denominator = np.maximum(gap,1)
        for delta in range(int(gap.max())):
            sel = gap>delta
            step = (drive[sel]-rod[sel])/denominator[sel]
            lo = rod[sel]+step*delta
            hi = lo+step
            a = jacobian(transition,x[sel],lo,hi)
            x[sel] = transition(x[sel],lo,hi)
            p[sel] = a@p[sel]@a.swapaxes(-1,-2)+q
        if not new.any():
            continue
        h = jacobian(observe,x[new],drive[new])
        pht = p[new]@h.swapaxes(-1,-2)
        gain = np.linalg.solve(h@pht+r,pht.swapaxes(-1,-2)).swapaxes(-1,-2)
        x[new] += (gain@(packet[new,k,:2]-observe(x[new],drive[new]))[...,None])[...,0]
        stable = np.eye(D)-gain@h
        p[new] = stable@p[new]@stable.swapaxes(-1,-2)+gain@r@gain.swapaxes(-1,-2)
        stamp[new] = last_used[new] = src[new,k]
        rod[new] = drive[new]
    for dt in range(int((time-stamp).max())):
        sel = time-stamp>dt
        x[sel] = transition(x[sel],rod[sel],rod[sel])
    # The first measurement-conditioned drive sample is held through the issue time.
    # Only the subsequent 20 schedule values are supplied as known inputs.
    schedule = data['rod'][:,ORIGINS[:,None]+np.arange(1,21)].reshape(-1,20)
    for following in schedule.T:
        x = transition(x,rod,following)
        rod = following
    assert np.isfinite(x).all()
    return observe(x,rod)[:,0].reshape(len(pk),len(ORIGINS)), x[:,8:]

def main():
    with (HERE/'independent.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['plant','family','method','run','mse20','bias20'])
        for pop in ['varied','structural']:
            for family in s2.FAMILIES:
                data = plant4.make(SEEDS,family,pop)
                for free in (False,True):
                    if pop=='structural' and not free:
                        continue
                    p,theta = run(data,pop,free)
                    e = p-data['clean'][:,ORIGINS+20]
                    for i,v in enumerate(e):
                        writer.writerow([pop,family,'free' if free else 'fixed',i,(v*v).mean(),v.mean()])
                    f.flush()
                    print(pop,family,free,'RMSE',np.sqrt((e*e).mean()),'log scales, bias range',theta.min(0),theta.max(0),flush=True)

if __name__=='__main__':
    main()
