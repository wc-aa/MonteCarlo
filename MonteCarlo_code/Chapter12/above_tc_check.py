import sys, numpy as np
sys.path.insert(0,'.')
import s8_2d_phase_transition as s8
L=48; M=L*L; T=0.65
for start, init in (("empty", np.zeros(M,dtype=int)), ("full", np.ones(M,dtype=int))):
    v=np.array([s8.run_lattice_gas_gcmc(-2.0,1.0,1/T,L,6000*M,init,seed=500+s+(start=="full")*50)[0] for s in range(6)])
    print(f"T={T} L={L} {start}: {v.mean():.4f} +/- {v.std(ddof=1)/np.sqrt(len(v)):.4f}  seeds {np.round(v,4)}", flush=True)
