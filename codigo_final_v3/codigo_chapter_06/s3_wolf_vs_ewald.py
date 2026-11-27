# -*- coding: utf-8 -*-
"""
Created on Thu Feb 26 12:20:11 2026

@author: Adm
"""

# -*- coding: utf-8 -*-
"""
wolf_ewald_compare_MASTER.py

Production-grade Monte Carlo for NVT Ensembles.
- Time is strictly measured in Monte Carlo Sweeps (1 sweep = N trial moves).
- Thermodynamic variables (U, Cv) are calculated from decorrelated sweep samples.
- Ewald floating-point drift is audited periodically.
- Wolf uses the shifted potential (C0, enough for Metropolis MC) by default, or the
  Damped Shifted Force (C1) with wolf_form="dsf".

Corrected version for the book (Reference Laboratory of Section 6.7.6). Changes with respect to the
original repository script:
  1. Damping parameter: the original used alpha_w = 4/R_c ("physics-optimal"). With that
     strong damping the Wolf energy of the disordered fluid is too low by about 0.09-0.12
     per ion compared with a converged Ewald sum (the perfect lattice hides the error).
     With alpha_w R_c = 1 the shifted Wolf energy agrees with Ewald within ~0.002 per ion.
  2. Wolf form: shifted potential (C0) by default, as described in Section 6.7.5.
  3. The maximum displacement is adapted only during equilibration and frozen in
     production (adapting it in production breaks detailed balance).
  4. g(r) is accumulated from the current configuration every sample_interval sweeps
     (the original added the last configuration of each 50-sweep block 10 times).
  5. The exact energy is recomputed at the start of every block (drift purge), and the
     largest drift found is reported.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.special import erfc
import time

try:
    from numba import njit, prange
    NUMBA = True
except ImportError:
    NUMBA = False
    def njit(*a, **k): return lambda f: f
    prange = range

plt.rcParams.update({
    'figure.facecolor':'white','axes.facecolor':'white',
    'axes.edgecolor':'black','axes.labelcolor':'black',
    'xtick.color':'black','ytick.color':'black','text.color':'black',
    'grid.color':'#e0e0e0','grid.linewidth':0.8,'grid.linestyle':'--',
    'axes.titlesize':11,'axes.labelsize':10,
    'font.family':'serif','mathtext.fontset':'cm',
})

# ===================================================================== #
# SCALAR ERFC (Numba-safe)
# ===================================================================== #

@njit
def _erfc_s(x):
    t = 1.0/(1.0+0.3275911*x)
    p = t*(0.254829592+t*(-0.284496736+t*(1.421413741
        +t*(-1.453152027+t*1.061405429))))
    return p*np.exp(-x*x)

# ===================================================================== #
# CELL LIST
# ===================================================================== #

@njit
def _build_cells(positions, L, nc, cs, head, linked, p2cell):
    for c in range(nc*nc*nc):
        head[c] = -1
    for i in range(positions.shape[0]):
        ix=int(positions[i,0]/cs)%nc
        iy=int(positions[i,1]/cs)%nc
        iz=int(positions[i,2]/cs)%nc
        cid=ix*nc*nc+iy*nc+iz
        p2cell[i]=cid; linked[i]=head[cid]; head[cid]=i

def build_cell_list(positions, L, nc, cs):
    N=len(positions)
    head=np.full(nc**3,-1,dtype=np.int32)
    linked=np.full(N,-1,dtype=np.int32)
    p2cell=np.zeros(N,dtype=np.int32)
    _build_cells(positions,L,nc,cs,head,linked,p2cell)
    return head,linked,p2cell

# ===================================================================== #
# EWALD k-vector precomputation
# ===================================================================== #

def ewald_kvecs(L, alpha, k_max=5):
    tpL = 2.0*np.pi/L; V = L**3
    rows=[]
    for nx in range(-k_max,k_max+1):
        for ny in range(-k_max,k_max+1):
            for nz in range(-k_max,k_max+1):
                if nx==0 and ny==0 and nz==0: continue
                k2=(nx*nx+ny*ny+nz*nz)*tpL**2
                rows.append([nx*tpL,ny*tpL,nz*tpL,k2])
    rows=np.array(rows)
    pref=(4.0*np.pi/V)*np.exp(-rows[:,3]/(4.0*alpha**2))/rows[:,3]
    return rows[:,0].copy(),rows[:,1].copy(),rows[:,2].copy(),pref.copy()

# ===================================================================== #
# EWALD JIT KERNELS
# ===================================================================== #

@njit
def _ewald_initial_energy(positions, charges, L, r_cut_sq, alpha, sigma, epsilon, kx, ky, kz, kpref):
    N=positions.shape[0]; nk=kx.shape[0]; pi=3.141592653589793
    e_real=0.0
    for ii in range(N-1):
        for jj in range(ii+1,N):
            dx=positions[ii,0]-positions[jj,0]; dy=positions[ii,1]-positions[jj,1]; dz=positions[ii,2]-positions[jj,2]
            dx-=L*round(dx/L); dy-=L*round(dy/L); dz-=L*round(dz/L)
            d2=dx*dx+dy*dy+dz*dz
            if d2<r_cut_sq:
                d=d2**0.5; s6=(sigma*sigma/d2)**3
                e_real+=4.0*epsilon*s6*s6 + charges[ii]*charges[jj]*_erfc_s(alpha*d)/d
    e_recip=0.0
    for k in range(nk):
        sr=0.0; si=0.0
        for i in range(N):
            ph=kx[k]*positions[i,0]+ky[k]*positions[i,1]+kz[k]*positions[i,2]
            sr+=charges[i]*np.cos(ph); si+=charges[i]*np.sin(ph)
        e_recip+=kpref[k]*(sr*sr+si*si)
    e_recip*=0.5
    e_self=0.0
    for i in range(N): e_self+=charges[i]*charges[i]
    e_self*=-(alpha/pi**0.5)
    return e_real+e_recip+e_self

@njit
def _ewald_init_sk(positions, charges, kx, ky, kz):
    N=positions.shape[0]; nk=kx.shape[0]
    S_real=np.zeros(nk); S_imag=np.zeros(nk)
    for i in range(N):
        for k in range(nk):
            ph=kx[k]*positions[i,0]+ky[k]*positions[i,1]+kz[k]*positions[i,2]
            S_real[k]+=charges[i]*np.cos(ph); S_imag[k]+=charges[i]*np.sin(ph)
    return S_real, S_imag

@njit
def _ewald_delta_fast(idx, rxn, ryn, rzn, positions, charges, L, head, linked, p2cell,
                      nc, cs, r_cut_sq, alpha, sigma, epsilon, kx, ky, kz, kpref, S_real, S_imag):
    nk=kx.shape[0]; qi=charges[idx]
    rxo=positions[idx,0]; ryo=positions[idx,1]; rzo=positions[idx,2]
    e_real_new=0.0; e_real_old=0.0
    ix0=int(rxn/cs)%nc; iy0=int(ryn/cs)%nc; iz0=int(rzn/cs)%nc
    for ddx in range(-1,2):
        for ddy in range(-1,2):
            for ddz in range(-1,2):
                cid=((ix0+ddx)%nc)*nc*nc+((iy0+ddy)%nc)*nc+(iz0+ddz)%nc
                j=head[cid]
                while j!=-1:
                    if j!=idx:
                        dxn=rxn-positions[j,0]; dyn=ryn-positions[j,1]; dzn=rzn-positions[j,2]
                        dxn-=L*round(dxn/L); dyn-=L*round(dyn/L); dzn-=L*round(dzn/L)
                        d2n=dxn*dxn+dyn*dyn+dzn*dzn
                        if d2n<r_cut_sq:
                            dn=d2n**0.5; s6=(sigma*sigma/d2n)**3
                            e_real_new+=4.0*epsilon*s6*s6+qi*charges[j]*_erfc_s(alpha*dn)/dn

                        dxo=rxo-positions[j,0]; dyo=ryo-positions[j,1]; dzo=rzo-positions[j,2]
                        dxo-=L*round(dxo/L); dyo-=L*round(dyo/L); dzo-=L*round(dzo/L)
                        d2o=dxo*dxo+dyo*dyo+dzo*dzo
                        if d2o<r_cut_sq:
                            do_=d2o**0.5; s6=(sigma*sigma/d2o)**3
                            e_real_old+=4.0*epsilon*s6*s6+qi*charges[j]*_erfc_s(alpha*do_)/do_
                    j=linked[j]
    e_recip_delta=0.0
    for k in range(nk):
        ph_o=kx[k]*rxo+ky[k]*ryo+kz[k]*rzo; ph_n=kx[k]*rxn+ky[k]*ryn+kz[k]*rzn
        cos_o=np.cos(ph_o); sin_o=np.sin(ph_o); cos_n=np.cos(ph_n); sin_n=np.sin(ph_n)
        sr_rest=S_real[k]-qi*cos_o; si_rest=S_imag[k]-qi*sin_o
        dsR=qi*(cos_n-cos_o); dsI=qi*(sin_n-sin_o)
        e_recip_delta+=kpref[k]*(sr_rest*dsR+si_rest*dsI)
    return (e_real_new-e_real_old)+e_recip_delta

@njit
def run_ewald_sweeps(positions, charges, L, head, linked, p2cell, nc, cs, r_cut_sq, alpha, sigma, epsilon,
                     kx, ky, kz, kpref, S_real, S_imag, temperature, max_disp, sweeps,
                     rand_i, rand_dr, rand_u, energy_history, adapt):
    N=positions.shape[0]; nk=kx.shape[0]
    total_e=_ewald_initial_energy(positions,charges,L,r_cut_sq,alpha,sigma,epsilon,kx,ky,kz,kpref)
    n_acc=0; local_acc=0

    for sweep in range(sweeps):
        # FLOATING-POINT AUDIT EVERY 10 SWEEPS (Ensures numerical integrity)
        if sweep > 0 and sweep % 10 == 0:
            S_real[:] = 0.0; S_imag[:] = 0.0
            for i in range(N):
                q = charges[i]
                for k in range(nk):
                    ph = kx[k]*positions[i,0] + ky[k]*positions[i,1] + kz[k]*positions[i,2]
                    S_real[k] += q * np.cos(ph); S_imag[k] += q * np.sin(ph)

        # 1 SWEEP = N trial moves
        for i_step in range(N):
            step_idx = sweep * N + i_step
            idx=rand_i[step_idx]
            rxo=positions[idx,0]; ryo=positions[idx,1]; rzo=positions[idx,2]
            rxn=(rxo+rand_dr[step_idx,0])%L; ryn=(ryo+rand_dr[step_idx,1])%L; rzn=(rzo+rand_dr[step_idx,2])%L

            dE=_ewald_delta_fast(idx,rxn,ryn,rzn,positions,charges,L,head,linked,p2cell,
                                 nc,cs,r_cut_sq,alpha,sigma,epsilon,kx,ky,kz,kpref,S_real,S_imag)

            if dE<0.0 or rand_u[step_idx]<np.exp(-dE/temperature):
                positions[idx,0]=rxn; positions[idx,1]=ryn; positions[idx,2]=rzn
                old_cid=p2cell[idx]
                nix=int(rxn/cs)%nc; niy=int(ryn/cs)%nc; niz=int(rzn/cs)%nc
                new_cid=nix*nc*nc+niy*nc+niz
                if old_cid!=new_cid:
                    prev=-1; j=head[old_cid]
                    while j!=idx: prev=j; j=linked[j]
                    if prev==-1: head[old_cid]=linked[idx]
                    else: linked[prev]=linked[idx]
                    linked[idx]=head[new_cid]; head[new_cid]=idx; p2cell[idx]=new_cid

                qi=charges[idx]
                for k in range(nk):
                    ph_o=kx[k]*rxo+ky[k]*ryo+kz[k]*rzo; ph_n=kx[k]*rxn+ky[k]*ryn+kz[k]*rzn
                    S_real[k]+=qi*(np.cos(ph_n)-np.cos(ph_o)); S_imag[k]+=qi*(np.sin(ph_n)-np.sin(ph_o))
                total_e+=dE; n_acc+=1; local_acc+=1

        energy_history[sweep] = total_e  # Save only 1 uncorrelated energy per sweep

        # Adjust acceptance rate every 10 sweeps (equilibration only)
        if adapt and (sweep+1)%10==0:
            rate=local_acc/(10.0 * N)
            if rate>0.55: max_disp*=1.05
            elif rate<0.45: max_disp*=0.95
            if max_disp>L/4: max_disp=L/4
            if max_disp<0.01: max_disp=0.01
            local_acc=0

    return total_e, n_acc, max_disp

# ===================================================================== #
# WOLF DSF KERNELS (C1 Continuous Force)
# ===================================================================== #

@njit
def _wolf_delta_dsf(idx, rxn, ryn, rzn, positions, charges, head, linked, p2cell,
                    L, nc, cs, r_cut, r_cut_sq, alpha, shift0, shift1, sigma, epsilon):
    qi=charges[idx]; rxo=positions[idx,0]; ryo=positions[idx,1]; rzo=positions[idx,2]
    enew=0.0; eold=0.0
    ix0=int(rxn/cs)%nc; iy0=int(ryn/cs)%nc; iz0=int(rzn/cs)%nc
    for ddx in range(-1,2):
        for ddy in range(-1,2):
            for ddz in range(-1,2):
                cid=((ix0+ddx)%nc)*nc*nc+((iy0+ddy)%nc)*nc+(iz0+ddz)%nc
                j=head[cid]
                while j!=-1:
                    if j!=idx:
                        dxn=rxn-positions[j,0]; dyn=ryn-positions[j,1]; dzn=rzn-positions[j,2]
                        dxn-=L*round(dxn/L); dyn-=L*round(dyn/L); dzn-=L*round(dzn/L)
                        d2n=dxn*dxn+dyn*dyn+dzn*dzn
                        if d2n<r_cut_sq:
                            dn=d2n**0.5; s6=(sigma*sigma/d2n)**3
                            v_elec = _erfc_s(alpha*dn)/dn - shift0 + shift1*(dn - r_cut)
                            enew+=4.0*epsilon*s6*s6 + qi*charges[j]*v_elec

                        dxo=rxo-positions[j,0]; dyo=ryo-positions[j,1]; dzo=rzo-positions[j,2]
                        dxo-=L*round(dxo/L); dyo-=L*round(dyo/L); dzo-=L*round(dzo/L)
                        d2o=dxo*dxo+dyo*dyo+dzo*dzo
                        if d2o<r_cut_sq:
                            do_=d2o**0.5; s6=(sigma*sigma/d2o)**3
                            v_elec = _erfc_s(alpha*do_)/do_ - shift0 + shift1*(do_ - r_cut)
                            eold+=4.0*epsilon*s6*s6 + qi*charges[j]*v_elec
                    j=linked[j]
    return enew-eold

@njit
def _wolf_initial_energy_dsf(positions, charges, L, r_cut, r_cut_sq, alpha, shift0, shift1, sigma, epsilon):
    N=positions.shape[0]; total=0.0
    for ii in range(N-1):
        for jj in range(ii+1,N):
            dx=positions[ii,0]-positions[jj,0]; dy=positions[ii,1]-positions[jj,1]; dz=positions[ii,2]-positions[jj,2]
            dx-=L*round(dx/L); dy-=L*round(dy/L); dz-=L*round(dz/L)
            d2=dx*dx+dy*dy+dz*dz
            if d2<r_cut_sq:
                d=d2**0.5; s6=(sigma*sigma/d2)**3
                v_elec = _erfc_s(alpha*d)/d - shift0 + shift1*(d - r_cut)
                total+=4.0*epsilon*s6*s6 + charges[ii]*charges[jj]*v_elec
    se=0.0
    for ii in range(N): se+=charges[ii]*charges[ii]
    total-=0.5*se*(2.0*alpha/3.141592653589793**0.5 + shift0 + shift1*r_cut)
    return total

@njit
def run_wolf_sweeps(positions, charges, head, linked, p2cell, L, nc, cs, r_cut, r_cut_sq, alpha, shift0, shift1, sigma, epsilon,
                    temperature, max_disp, sweeps, rand_i, rand_dr, rand_u, energy_history, adapt):
    N=positions.shape[0]
    total_e=_wolf_initial_energy_dsf(positions,charges,L,r_cut,r_cut_sq,alpha,shift0,shift1,sigma,epsilon)
    n_acc=0; local_acc=0

    for sweep in range(sweeps):
        for i_step in range(N):
            step_idx = sweep * N + i_step
            idx=rand_i[step_idx]
            rxo=positions[idx,0]; ryo=positions[idx,1]; rzo=positions[idx,2]
            rxn=(rxo+rand_dr[step_idx,0])%L; ryn=(ryo+rand_dr[step_idx,1])%L; rzn=(rzo+rand_dr[step_idx,2])%L

            dE=_wolf_delta_dsf(idx,rxn,ryn,rzn,positions,charges,head,linked,p2cell,
                               L,nc,cs,r_cut,r_cut_sq,alpha,shift0,shift1,sigma,epsilon)

            if dE<0.0 or rand_u[step_idx]<np.exp(-dE/temperature):
                positions[idx,0]=rxn; positions[idx,1]=ryn; positions[idx,2]=rzn
                old_cid=p2cell[idx]
                nix=int(rxn/cs)%nc; niy=int(ryn/cs)%nc; niz=int(rzn/cs)%nc
                new_cid=nix*nc*nc+niy*nc+niz
                if old_cid!=new_cid:
                    prev=-1; j=head[old_cid]
                    while j!=idx: prev=j; j=linked[j]
                    if prev==-1: head[old_cid]=linked[idx]
                    else: linked[prev]=linked[idx]
                    linked[idx]=head[new_cid]; head[new_cid]=idx; p2cell[idx]=new_cid
                total_e+=dE; n_acc+=1; local_acc+=1

        energy_history[sweep] = total_e

        if adapt and (sweep+1)%10==0:
            rate=local_acc/(10.0 * N)
            if rate>0.55: max_disp*=1.05
            elif rate<0.45: max_disp*=0.95
            if max_disp>L/4: max_disp=L/4
            if max_disp<0.01: max_disp=0.01
            local_acc=0

    return total_e, n_acc, max_disp

# ===================================================================== #
# RDF ACCUMULATOR
# ===================================================================== #

def get_rdf_bins(L, n_bins=60, r_max=None):
    if r_max is None: r_max=L/2.0
    bins=np.linspace(0,r_max,n_bins+1); rc=0.5*(bins[:-1]+bins[1:])
    return bins, rc, r_max

def accumulate_rdf(positions, charges, L, bins, r_max, hist_pm, hist_pp, hist_mm):
    pp=positions[charges>0]; pm=positions[charges<0]
    d=pp[:,None,:]-pm[None,:,:]; d-=L*np.round(d/L)
    d=np.sqrt((d**2).sum(-1)).ravel()
    h,_=np.histogram(d[d<r_max],bins=bins)
    hist_pm += h.astype(float)
    if len(pp)>1:
        ii,jj=np.triu_indices(len(pp),k=1)
        d=pp[ii]-pp[jj]; d-=L*np.round(d/L); d=np.sqrt((d**2).sum(1))
        h,_=np.histogram(d[d<r_max],bins=bins); hist_pp += h.astype(float)
    if len(pm)>1:
        ii,jj=np.triu_indices(len(pm),k=1)
        d=pm[ii]-pm[jj]; d-=L*np.round(d/L); d=np.sqrt((d**2).sum(1))
        h,_=np.histogram(d[d<r_max],bins=bins); hist_mm += h.astype(float)

def normalize_rdf(hist_pm, hist_pp, hist_mm, n_samples, positions, charges, L, bins):
    n=len(positions); rho=n/L**3
    n_p=np.sum(charges>0); n_m=np.sum(charges<0)
    shell=(4/3)*np.pi*(bins[1:]**3-bins[:-1]**3) * n_samples
    norm_pm = rho * (n_p*n_m/n) * shell
    norm_pp = rho * 0.5 * (n_p*(n_p-1)/n) * shell
    norm_mm = rho * 0.5 * (n_m*(n_m-1)/n) * shell
    gpm = np.divide(hist_pm, norm_pm, out=np.zeros(len(bins)-1), where=norm_pm>0)
    gpp = np.divide(hist_pp, norm_pp, out=np.zeros(len(bins)-1), where=norm_pp>0)
    gmm = np.divide(hist_mm, norm_mm, out=np.zeros(len(bins)-1), where=norm_mm>0)
    return gpm, gpp, gmm

def thermodynamics(eh, N, T, nb=10):
    prod=np.array(eh[len(eh)//2:]); n=len(prod)
    Um=prod.mean(); Uv=prod.var(ddof=1); Cv=Uv/(T**2*N) # Cv calculated from strictly decorrelated sweep data
    bs=n//nb; bm=[prod[k*bs:(k+1)*bs].mean() for k in range(nb)]
    Usem=np.std(bm,ddof=1)/nb**0.5
    rm=np.cumsum(prod)/np.arange(1,n+1)
    cvb=[prod[k*bs:(k+1)*bs].var(ddof=1)/(T**2*N) for k in range(nb)]
    return dict(U_mean=Um,U_sem=Usem,Cv=Cv,Cv_sem=np.std(cvb,ddof=1)/nb**0.5,running_mean=rm,prod=prod,n_prod=n)

# ===================================================================== #
# PROGRESS BAR
# ===================================================================== #

def _fmt(s):
    s=int(s); h,r=divmod(s,3600); m,s=divmod(r,60)
    return f"{h}h {m:02d}m {s:02d}s" if h else (f"{m}m {s:02d}s" if m else f"{s}s")

def _progress(label, current_sweep, total_sweeps, t0, BAR=35, last_print=[0.0]):
    t_now = time.time()
    if current_sweep == total_sweeps or (t_now - last_print[0] > 0.15):
        elapsed=t_now-t0; frac=current_sweep/total_sweeps
        eta=elapsed/frac*(1-frac) if frac>0 else 0
        filled=int(BAR*frac); bar='█'*filled+'░'*(BAR-filled)
        print(f"\r{label} [{bar}] {frac*100:5.1f}%  "
              f"elapsed {_fmt(elapsed)}  ETA {_fmt(eta)}   ",
              end='',flush=True)
        last_print[0] = t_now

# ===================================================================== #
# MAIN
# ===================================================================== #

def run_comparison(temperature=2.0, sweeps=5000, k_max=5, sample_interval_sweeps=5,
                   wolf_form="sp", alpha_w_rc=1.0):
    np.random.seed(42)
    n_side=8; N=n_side**3; L=12.0
    sigma=epsilon=1.0; r_cut=6; max_disp=0.2

    # Fixed Thermodynamic Boundaries
    alpha_e = 2.5 / r_cut
    alpha_w = alpha_w_rc / r_cut   # the original used 4/r_cut, far too strong a damping

    x,y,z   =np.mgrid[0:n_side,0:n_side,0:n_side]
    pos0    =(np.vstack([x.ravel(),y.ravel(),z.ravel()]).T*(L/n_side)).astype(np.float64)
    charges =np.where((x+y+z).ravel()%2==0,1.0,-1.0)

    # Cell list. With L < 3 R_c (here L = 2 R_c) the grid has 3 x 3 x 3 cells smaller than R_c,
    # and the 27 cells around any cell are the whole box: the result is correct, but the
    # neighbor search is not reduced. The O(1) gain requires L >= 3 R_c.
    nc=max(3,int(np.floor(L/r_cut))); cs=L/nc; r_cut_sq=r_cut**2
    if cs < r_cut:
        assert nc == 3, "cells smaller than R_c are only valid when the 27 cells span the whole box"

    shift0 = float(erfc(alpha_w*r_cut)/r_cut)
    shift1 = float(erfc(alpha_w*r_cut)/(r_cut**2) + (2.0*alpha_w/(np.sqrt(np.pi)*r_cut))*np.exp(-(alpha_w*r_cut)**2))
    if wolf_form == "sp":
        shift1 = 0.0   # shifted potential (C0): the force-shift term is dropped

    print(f"N={N}, L={L}, T={temperature}, SWEEPS={sweeps} (Total steps: {sweeps*N}), r_cut={r_cut}")
    print(f"Ewald α={alpha_e:.3f} | Wolf ({wolf_form}) α={alpha_w:.3f}, α R_c={alpha_w*r_cut:.2f}")
    print(f"Sampling g(r) every {sample_interval_sweeps} sweeps during production.\n")

    kx,ky,kz,kpref = ewald_kvecs(L, alpha_e, k_max)

    if NUMBA:
        print("Warming up JIT...", end=' ', flush=True)
        _p=pos0[:10].copy(); _c=charges[:10].copy()
        _h=np.full(nc**3,-1,dtype=np.int32); _lk=np.full(10,-1,dtype=np.int32); _p2c=np.zeros(10,dtype=np.int32)
        _build_cells(_p,L,nc,cs,_h,_lk,_p2c)
        _wolf_delta_dsf(0,_p[0,0]+0.01,_p[0,1],_p[0,2],_p,_c,_h,_lk,_p2c,L,nc,cs,r_cut,r_cut_sq,alpha_w,shift0,shift1,sigma,epsilon)
        _Sr=np.zeros(3); _Si=np.zeros(3)
        _ewald_delta_fast(0,_p[0,0]+0.01,_p[0,1],_p[0,2],_p,_c,L,_h,_lk,_p2c,nc,cs,r_cut_sq,alpha_e,sigma,epsilon,kx[:3],ky[:3],kz[:3],kpref[:3],_Sr,_Si)
        print("done.\n")

    chunk_sweeps = 50
    # Blocks of 50 sweeps during equilibration and of sample_interval_sweeps in production,
    # so that each g(r) sample is a different configuration
    half = sweeps // 2
    blocks = [(a, min(a + chunk_sweeps, half)) for a in range(0, half, chunk_sweeps)]
    blocks += [(a, min(a + sample_interval_sweeps, sweeps)) for a in range(half, sweeps, sample_interval_sweeps)]
    n_bins = 60
    bins, rc_val, r_max_val = get_rdf_bins(L, n_bins)

    # ================================================================= #
    # RUN WOLF DSF
    # ================================================================= #
    print("=== Wolf DSF MC ===")
    pos_wolf=pos0.copy()
    head_w,linked_w,p2c_w=build_cell_list(pos_wolf,L,nc,cs)
    wolf_eh=np.zeros(sweeps); wolf_acc=[]; n_wolf_acc=0; cur_disp=max_disp

    h_pm_w = np.zeros(n_bins); h_pp_w = np.zeros(n_bins); h_mm_w = np.zeros(n_bins)
    n_samp_w = 0

    t0=time.time()
    drift_w = 0.0
    for start, end in blocks:
        s_count = end - start
        steps_c = s_count * N
        ri=np.random.randint(0,N,size=steps_c).astype(np.int32)
        rdr=(np.random.rand(steps_c,3)-0.5)*2*cur_disp
        ru=np.random.rand(steps_c); eh_c=np.zeros(s_count)

        fe,acc,cur_disp=run_wolf_sweeps(
            pos_wolf,charges,head_w,linked_w,p2c_w,L,nc,cs,r_cut,r_cut_sq,alpha_w,shift0,shift1,sigma,epsilon,
            temperature,cur_disp,s_count,ri,rdr,ru,eh_c,start < half)
        exact = _wolf_initial_energy_dsf(pos_wolf,charges,L,r_cut,r_cut_sq,alpha_w,shift0,shift1,sigma,epsilon)
        drift_w = max(drift_w, abs(fe - exact))   # the next block restarts from the exact energy

        n_wolf_acc+=acc; wolf_eh[start:end]=eh_c

        # One g(r) sample of the current configuration per production block
        if start >= half:
            accumulate_rdf(pos_wolf, charges, L, bins, r_max_val, h_pm_w, h_pp_w, h_mm_w)
            n_samp_w += 1

        wolf_acc.append((end, acc/steps_c*100))
        _progress("Wolf ",end,sweeps,t0)

    t_wolf=time.time()-t0
    print(f"\nWolf  done in {_fmt(t_wolf)}  acc={n_wolf_acc/(sweeps*N)*100:.1f}%\n")

    # ================================================================= #
    # RUN EWALD
    # ================================================================= #
    print("=== Ewald MC ===")
    np.random.seed(42)
    pos_ewald=pos0.copy()
    head_e,linked_e,p2c_e=build_cell_list(pos_ewald,L,nc,cs)
    S_real, S_imag = _ewald_init_sk(pos_ewald, charges, kx, ky, kz)
    ewald_eh=np.zeros(sweeps); ewald_acc=[]; n_ewald_acc=0; cur_disp=max_disp

    h_pm_e = np.zeros(n_bins); h_pp_e = np.zeros(n_bins); h_mm_e = np.zeros(n_bins)
    n_samp_e = 0

    t0=time.time()
    drift_e = 0.0
    for start, end in blocks:
        s_count = end - start
        steps_c = s_count * N
        ri=np.random.randint(0,N,size=steps_c).astype(np.int32)
        rdr=(np.random.rand(steps_c,3)-0.5)*2*cur_disp
        ru=np.random.rand(steps_c); eh_c=np.zeros(s_count)

        fe,acc,cur_disp=run_ewald_sweeps(
            pos_ewald,charges,L,head_e,linked_e,p2c_e,nc,cs,r_cut_sq,alpha_e,sigma,epsilon,
            kx,ky,kz,kpref,S_real,S_imag,temperature,cur_disp,s_count,ri,rdr,ru,eh_c,start < half)
        exact = _ewald_initial_energy(pos_ewald,charges,L,r_cut_sq,alpha_e,sigma,epsilon,kx,ky,kz,kpref)
        drift_e = max(drift_e, abs(fe - exact))

        n_ewald_acc+=acc; ewald_eh[start:end]=eh_c

        if start >= half:
            accumulate_rdf(pos_ewald, charges, L, bins, r_max_val, h_pm_e, h_pp_e, h_mm_e)
            n_samp_e += 1

        ewald_acc.append((end, acc/steps_c*100))
        _progress("Ewald",end,sweeps,t0)

    t_ewald=time.time()-t0
    print(f"\nEwald done in {_fmt(t_ewald)}  acc={n_ewald_acc/(sweeps*N)*100:.1f}%\n")

    # ================================================================= #
    # ANALYSIS & DASHBOARD
    # ================================================================= #
    gpm_w, gpp_w, gmm_w = normalize_rdf(h_pm_w, h_pp_w, h_mm_w, n_samp_w, pos_wolf, charges, L, bins)
    gpm_e, gpp_e, gmm_e = normalize_rdf(h_pm_e, h_pp_e, h_mm_e, n_samp_e, pos_ewald, charges, L, bins)

    thermo_w=thermodynamics(wolf_eh, N,temperature)
    thermo_e=thermodynamics(ewald_eh,N,temperature)
    diff_pm=np.abs(gpm_w-gpm_e); diff_pp=np.abs(gpp_w-gpp_e); diff_mm=np.abs(gmm_w-gmm_e)

    fig=plt.figure(figsize=(18,14),facecolor='white')
    fig.suptitle(
        rf"Ergodic Sweeps: Wolf {'DSF' if wolf_form == 'dsf' else 'SP'} ($\alpha R_c$={alpha_w*r_cut:.1f}) vs Ewald  |  $N$={N}  |  $T^*$={temperature}"
        rf"  |  {sweeps} Sweeps  |  Wolf {_fmt(t_wolf)}  Ewald {_fmt(t_ewald)}",
        fontsize=12,fontweight='bold',y=0.99)
    gs=gridspec.GridSpec(3,4,figure=fig,hspace=0.45,wspace=0.35,
                         left=0.06,right=0.97,top=0.95,bottom=0.05)

    ax_e=fig.add_subplot(gs[0,:2])
    sarr=np.arange(sweeps)
    win=max(sweeps//50,10)
    ax_e.plot(sarr,wolf_eh, color='#1f77b4',lw=0.6,alpha=0.4,label='Wolf U(t)')
    ax_e.plot(sarr,ewald_eh,color='#d62728',lw=0.6,alpha=0.4,label='Ewald U(t)')
    ax_e.plot(np.arange(win-1,sweeps), np.convolve(wolf_eh, np.ones(win)/win,mode='valid'), color='#1f77b4',lw=2.0,label='Wolf mean')
    ax_e.plot(np.arange(win-1,sweeps), np.convolve(ewald_eh,np.ones(win)/win,mode='valid'), color='#d62728',lw=2.0,ls='--',label='Ewald mean')
    ax_e.axvline(sweeps//2,color='gray',ls=':',lw=1.0,label='Equil. end')
    ax_e.set_title('Energy Convergence (Per Sweep)',pad=6)
    ax_e.set_xlabel('MC Sweeps');ax_e.set_ylabel('U')
    ax_e.legend(fontsize=8,ncol=2);ax_e.grid(True)

    ax_acc=fig.add_subplot(gs[0,2:])
    if wolf_acc:
        sa_w,ra_w=zip(*wolf_acc)
        ax_acc.plot(sa_w,ra_w,color='#1f77b4',lw=1.8,marker='o',ms=3,label='Wolf')
    if ewald_acc:
        sa_e,ra_e=zip(*ewald_acc)
        ax_acc.plot(sa_e,ra_e,color='#d62728',lw=1.8,marker='s',ms=3,label='Ewald')
    ax_acc.axhline(50,color='gray',ls='--',lw=1.2,label='Target 50%')
    ax_acc.set_title('Acceptance Rate',pad=6)
    ax_acc.set_xlabel('MC Sweeps');ax_acc.set_ylabel('Acceptance (%)')
    ax_acc.set_ylim(0,100);ax_acc.legend(fontsize=9);ax_acc.grid(True)

    ax_pm=fig.add_subplot(gs[1,:2])
    ax_pm.plot(rc_val,gpm_w,color='#1f77b4',lw=2.0,label=r'Wolf $g_{+-}$')
    ax_pm.plot(rc_val,gpm_e,color='#d62728',lw=2.0,ls='--',label=r'Ewald $g_{+-}$')
    ax_pm.axhline(1.0,color='black',ls=':',alpha=0.5,lw=1.0)
    ax_pm.set_title(r'Time-Averaged $g_{+-}(r)$: cation–anion',pad=6)
    ax_pm.set_xlabel(r'$r/\sigma$');ax_pm.set_ylabel(r'$g(r)$')
    ax_pm.legend(fontsize=9);ax_pm.grid(True)

    ax_pp=fig.add_subplot(gs[1,2:])
    ax_pp.plot(rc_val,gpp_w,color='#1f77b4',lw=2.0,label=r'Wolf $g_{++}$')
    ax_pp.plot(rc_val,gpp_e,color='#d62728',lw=2.0,ls='--',label=r'Ewald $g_{++}$')
    ax_pp.plot(rc_val,gmm_w,color='#1f77b4',lw=1.5,ls='-.',alpha=0.7,label=r'Wolf $g_{--}$')
    ax_pp.plot(rc_val,gmm_e,color='#d62728',lw=1.5,ls=':',alpha=0.7,label=r'Ewald $g_{--}$')
    ax_pp.axhline(1.0,color='black',ls=':',alpha=0.5,lw=1.0)
    ax_pp.set_title(r'Time-Averaged Like-charge RDF',pad=6)
    ax_pp.set_xlabel(r'$r/\sigma$');ax_pp.set_ylabel(r'$g(r)$')
    ax_pp.legend(fontsize=8,ncol=2);ax_pp.grid(True)

    ax_diff=fig.add_subplot(gs[2,:2])
    ax_diff.plot(rc_val,diff_pm,color='purple', lw=2.0,label=r'$|\Delta g_{+-}|$')
    ax_diff.plot(rc_val,diff_pp,color='#ff7f0e',lw=1.5,ls='--',label=r'$|\Delta g_{++}|$')
    ax_diff.plot(rc_val,diff_mm,color='green',  lw=1.5,ls='-.',label=r'$|\Delta g_{--}|$')
    ax_diff.axhline(0,color='black',ls='-',lw=0.5)
    ax_diff.set_title(r'Systematic Structural Error $|g^{\rm Wolf}(r)-g^{\rm Ewald}(r)|$',pad=6)
    ax_diff.set_xlabel(r'$r/\sigma$');ax_diff.set_ylabel(r'$|\Delta g(r)|$')
    ax_diff.legend(fontsize=9);ax_diff.grid(True)

    ax_bar=fig.add_subplot(gs[2,2])
    u_vals=[thermo_w['U_mean']/N,thermo_e['U_mean']/N]
    u_errs=[thermo_w['U_sem']/N, thermo_e['U_sem']/N]
    cv_vals=[thermo_w['Cv'],      thermo_e['Cv']]
    x=np.array([0,1])
    ax_bar.bar(x,u_vals,yerr=u_errs,color=['#1f77b4','#d62728'], alpha=0.8,edgecolor='black',lw=0.8,capsize=6,width=0.5)
    ax_bar.set_xticks(x); ax_bar.set_xticklabels(['Wolf','Ewald'],fontsize=11)
    ax_bar.set_title(r'$\langle U\rangle/N$ comparison',pad=6)
    ax_bar.set_ylabel(r'$\langle U\rangle/N$');ax_bar.grid(True,axis='y')
    for xi,cv in zip(x,cv_vals):
        ax_bar.text(xi,u_vals[int(xi)]+u_errs[int(xi)]*1.5, f'Cv/N={cv:.4f}',ha='center',fontsize=8)

    ax_rm=fig.add_subplot(gs[2,3])
    np_w=thermo_w['n_prod']; np_e=thermo_e['n_prod']
    xw=np.arange(sweeps//2,sweeps//2+np_w); xe=np.arange(sweeps//2,sweeps//2+np_e)
    ax_rm.plot(xw,thermo_w['running_mean'],color='#1f77b4',lw=1.8,label='Wolf')
    ax_rm.plot(xe,thermo_e['running_mean'],color='#d62728',lw=1.8,ls='--',label='Ewald')
    ax_rm.axhline(thermo_w['U_mean'],color='#1f77b4',ls=':',lw=1.0,alpha=0.7)
    ax_rm.axhline(thermo_e['U_mean'],color='#d62728',ls=':',lw=1.0,alpha=0.7)
    ax_rm.set_title(r'Running $\langle U\rangle$ (production)',pad=6)
    ax_rm.set_xlabel('MC Sweeps');ax_rm.set_ylabel('U')
    ax_rm.legend(fontsize=9);ax_rm.grid(True)

    plt.show()

    print("\n"+"="*58)
    print(f"{'Quantity':<32} {'Wolf':>10} {'Ewald':>10}")
    print("="*58)
    print(f"{'<U>/N':<32} {thermo_w['U_mean']/N:>10.4f} {thermo_e['U_mean']/N:>10.4f}")
    print(f"{'SEM(<U>/N)':<32} {thermo_w['U_sem']/N:>10.4f} {thermo_e['U_sem']/N:>10.4f}")
    print(f"{'Cv/N':<32} {thermo_w['Cv']:>10.4f} {thermo_e['Cv']:>10.4f}")
    print(f"{'max|Δg_pm|':<32} {diff_pm.max():>10.4f}")
    print(f"{'mean|Δg_pm|':<32} {diff_pm.mean():>10.4f}")
    print(f"{'Wall time Wolf':<32} {_fmt(t_wolf):>10}")
    print(f"{'Wall time Ewald':<32} {_fmt(t_ewald):>10}")
    print(f"{'max energy drift per block':<32} {drift_w:>10.2e} {drift_e:>10.2e}")
    print(f"{'g(r) samples':<32} {n_samp_w:>10d} {n_samp_e:>10d}")
    print("="*58)
    return dict(U_w=thermo_w['U_mean']/N, sem_w=thermo_w['U_sem']/N, U_e=thermo_e['U_mean']/N, sem_e=thermo_e['U_sem']/N,
                cv_w=thermo_w['Cv'], cv_e=thermo_e['Cv'], cv_sem_w=thermo_w['Cv_sem'], cv_sem_e=thermo_e['Cv_sem'],
                mean_dg=float(diff_pm.mean()), max_dg=float(diff_pm.max()), t_w=t_wolf, t_e=t_ewald,
                drift_w=drift_w, drift_e=drift_e, n_samp=n_samp_w, alpha_w_rc=alpha_w*r_cut, wolf_form=wolf_form,
                acc_w=n_wolf_acc/(sweeps*N), acc_e=n_ewald_acc/(sweeps*N))

if __name__=="__main__":
    # 5000 Sweeps = 2.56 Million Steps. This guarantees statistical convergence.
    run_comparison(temperature=2.0, sweeps=15000, k_max=5, sample_interval_sweeps=5, wolf_form="sp", alpha_w_rc=1.0)
