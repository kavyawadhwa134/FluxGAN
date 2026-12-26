"""Simulator-only forecast benchmark. Derived from the local ICTP26 project,
06_digital_twin/simulate_reactor_dynamics.py. See SIMULATOR.md for provenance.
Only the normal-operation equations are used. No plant interface.
"""
import json
import hashlib
from pathlib import Path
import numpy as np
import scipy
from scipy.integrate import solve_ivp

ROOT=Path(__file__).resolve().parent
SPLITS={'train':(11000,96),'val':(12000,20),'cal':(13000,24),
        'Normal':(14000,24),'Shift':(15000,24),'Delay':(16000,24),'Drift':(17000,24)}
COLUMNS=['true_power_pct_nominal','true_coolant_K','delivered_power_pct',
         'delivered_coolant_K','delivered_rod_pct','packet_source_time_s']
T=240
WARM=120
BETA_I=np.array([2.1e-4,1.41e-3,1.27e-3,2.55e-3,7.4e-4,2.7e-4])
DECAY=np.array([0.0124,0.0305,0.111,0.301,1.14,3.01])
BETA=float(BETA_I.sum())
GEN=2e-5
G=1./320
W=1./15
Y0=np.r_[1.,BETA_I/(GEN*DECAY),900.,580.]

def rhs(y,rod):
    n=y[0]
    c=y[1:7]
    tf,tc=y[7:]
    rho=1.5e-4*(55.-rod)-2.6e-5*(tf-900.)-1.2e-5*(tc-580.)+.09*((.72-6.5e-4*(tc-580.))-.72)
    dn=(rho-BETA)/GEN*n+np.sum(DECAY*c)
    dc=BETA_I/GEN*n-DECAY*c
    dtf=(n-G*(tf-tc))/(6.*G)
    dtc=(G*(tf-tc)-W*(tc-565.))/(3.*W)
    return [dn,*dc,dtf,dtc]

def solve(rod,tight=False):
    grid=np.arange(len(rod),dtype=float)
    def f(t,y):
        return rhs(y,float(np.interp(t,grid,rod)))
    sol=solve_ivp(f,(0.,grid[-1]),Y0,t_eval=grid,method='LSODA',
                  rtol=1e-9 if tight else 1e-7,atol=1e-11 if tight else 1e-9,
                  max_step=.25 if tight else 1.)
    if not sol.success or len(sol.t)!=len(grid) or not np.isfinite(sol.y).all():
        raise RuntimeError(sol.message)
    return np.column_stack((100.*sol.y[0],sol.y[8]))

def drive(mode,rng):
    t=np.arange(WARM+T,dtype=float)
    periods=rng.uniform([160,65],[300,110])
    if mode=='Shift':
        periods=rng.uniform([112,42],[145,60])
    phases=rng.uniform(0,2*np.pi,size=2)
    amp=rng.uniform([1.1,.18],[1.55,.45])
    freq=np.broadcast_to(1/periods,(len(t),2)).copy()
    if mode=='Drift':
        f=np.clip((t-WARM)/T,0.,1.)
        freq*=1+.8*f[:,None]
    angle=phases+2*np.pi*(np.cumsum(freq,axis=0)-freq)
    envelope=.5-.5*np.cos(np.pi*np.minimum(t/30,1.))
    return 55.-envelope*(np.sin(angle)@amp)

def make(seed,mode):
    streams=np.random.SeedSequence(seed).spawn(3)
    rdrive,rnoise,rpack=[np.random.default_rng(s) for s in streams]
    rod=drive(mode,rdrive)
    clean=solve(rod)[WARM:]
    raw=np.column_stack((clean,rod[WARM:]))+rnoise.normal(size=(T,3))*[.30,.30,.05]
    mixed=mode in ('train','val','cal') and seed%2==1
    lag=2 if mode=='Delay' else int(rpack.integers(0,2)) if mixed else 0
    valid=np.arange(T)>=lag
    if mode=='Delay' or mixed:
        valid &= rpack.random(T) >= (.10 if mode=='Delay' else .025)
        for j in rpack.choice(np.arange(30,T-12),size=4 if mode=='Delay' else 1,replace=False):
            valid[j:j+(int(rpack.integers(5,11)) if mode=='Delay' else 3)]=False
    valid[lag]=True
    source=np.maximum.accumulate(np.where(valid,np.arange(T)-lag,-1))
    arrived=raw[source.clip(0)]
    arrived[source<0]=[100.,580.,55.]
    return np.column_stack((clean,arrived,source))

def sha(file):
    return hashlib.sha256((ROOT/file).read_bytes()).hexdigest()

def main():
    runs={}
    for k,(start,n) in SPLITS.items():
        runs[k]=np.stack([make(i,k) for i in range(start,start+n)])
        print(k,runs[k].shape,flush=True)
    np.savez(ROOT/'data.npz',**runs)
    meta=dict(generator_sha256=sha('generate.py'),data_sha256=sha('data.npz'),
              columns=COLUMNS,split_seed_start_count=SPLITS,numpy=np.__version__,
              scipy=scipy.__version__,warm_up_s=WARM,record_count=T)
    (ROOT/'data_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    main()
