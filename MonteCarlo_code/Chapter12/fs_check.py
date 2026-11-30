import sys, numpy as np
sys.path.insert(0,'.')
import s8_2d_phase_transition as s8
for T in (0.48, 0.52):
    for L in (24, 96):
        M=L*L
        v=[s8.run_lattice_gas_gcmc(-2.0,1.0,1/T,L,2000*M,np.zeros(M,dtype=int),seed=s)[0] for s in (5,6)]
        print(f"T={T} L={L} empty: {np.mean(v):.4f} (seeds {v[0]:.4f}, {v[1]:.4f}) exact {s8.onsager_yang_coverages(1.0,1/T)[0]:.4f}", flush=True)
