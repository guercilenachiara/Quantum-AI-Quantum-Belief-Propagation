"""Noise beyond CNOT depolarizing on one equality node (n = 3): decoherence, coherent ZZ crosstalk,
correlated bursts, read-out errors, linear connectivity. Times in microseconds (t2: layer with a CNOT,
t1: layer of one-qubit gates). Run from anywhere: writes results/ext_noise_realistic.csv.
Checked against PennyLane's default.mixed in tests/test_qbp.py.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np  # noqa: E402
import pennylane as qml  # noqa: E402

import qbp.noise as N  # noqa: E402
from qbp.amplification import optimal_iterations  # noqa: E402
from qbp.grid import decode, gaussian_probs, grid_around  # noqa: E402
from qbp.noise import count_cnot, equality_gates, noisy_equality_node, noisy_probs  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")


def chan(rho,w,q,g,l):  # amplitude damping g, phase damping l on wire w
    f=np.moveaxis(rho,(w,q+w),(0,1)).copy(); e=f[1,1].copy(); f[0,0]+=g*e; f[1,1]=(1-g)*e; c=np.sqrt((1-g)*(1-l)); f[0,1]*=c; f[1,0]*=c
    return np.moveaxis(f,(0,1),(w,q+w))
def layers(ops,q):
    d=[0]*q; out={}
    for o in ops:
        L=max(d[w] for w in o.wires); out.setdefault(L,[]).append(o)
        for w in o.wires: d[w]=L+1
    return [out[i] for i in sorted(out)]
def sim(ops,q,n,p2,T1=None,T2=None,t2=.1,t1=.02,xi=0.,burst=0.,ro=0.):
    rho=np.zeros((2,)*(2*q),complex); rho[(0,)*(2*q)]=1
    for L in layers(ops,q):
        two=any(o.name=="CNOT" for o in L)
        for o in L:
            if o.name=="CNOT":
                c,t=o.wires; rho=N._depolarize(N._cnot(rho,c,t,q),c,t,p2,q) if p2 else N._cnot(rho,c,t,q)
                for s in (c,t):      # coherent ZZ crosstalk with the neighbouring idle wires
                    for nb in (s-1,s+1):
                        if xi and 0<=nb<q and nb not in (c,t): 
                            ph=np.exp(-1j*xi*np.array([[1,-1],[-1,1]])/2); sh=[1]*(2*q)
                            a,b=min(s,nb),max(s,nb); k1=list(sh);k1[a]=2;k1[b]=2; k2=list(sh);k2[q+a]=2;k2[q+b]=2
                            rho=rho*ph.reshape(k1)*ph.conj().reshape(k2)
                if burst:            # correlated error: simultaneous X on all qubits
                    rho=(1-burst)*rho+burst*np.flip(rho)
            else: rho=N._one_qubit(rho,np.asarray(qml.matrix(o),complex),o.wires[0],q)
        if T1:
            dt=t2 if two else t1; g=1-np.exp(-dt/T1); l=1-np.exp(-2*dt*(1/T2-1/(2*T1)))
            for w in range(q): rho=chan(rho,w,q,g,l)
    pr=np.real(np.diagonal(rho.reshape(2**q,2**q))).reshape((2,)*q)
    for ax in range(2*n): pr=(1-ro)*pr+ro*np.flip(pr,ax)
    return pr.reshape(2**n,2**n,-1).sum(2)
def stat(J, g, ideal):
    """(fraction kept, error of the mean, variance ratio, total variation distance)."""
    pz = J[:, 0] / J[:, 0].sum()
    d, i = decode(pz, *g), decode(ideal, *g)
    return J[:, 0].sum(), d[0] - i[0], d[1] / i[1], 0.5 * np.abs(pz - ideal).sum()
def line(ops,q):   # greedy SWAP routing on a line, qubits back-mapped at the end
    pos=list(range(q)); out=[]
    for o in ops:
        if o.name!="CNOT": out.append(qml.map_wires(o,{o.wires[0]:pos[o.wires[0]]})); continue
        c,t=o.wires
        while abs(pos[c]-pos[t])>1:
            s=pos[c]; e=s+(1 if pos[t]>s else -1); out+= [qml.CNOT([s,e]),qml.CNOT([e,s]),qml.CNOT([s,e])]
            j=pos.index(e); pos[c],pos[j]=e,s
        out.append(qml.CNOT([pos[c],pos[t]]))
    return out,pos


MODELS = [("CNOT 1e-3", dict(p2=1e-3)), ("CNOT 1e-3, read-out 1%", dict(p2=1e-3, ro=0.01)),
          ("CNOT 1e-3, burst 1e-4", dict(p2=1e-3, burst=1e-4)), ("CNOT 1e-3, ZZ 0.02", dict(p2=1e-3, xi=0.02)),
          ("CNOT 1e-3, T1=T2=200us", dict(p2=1e-3, T1=200, T2=200)),
          ("CNOT 1e-3, T1=100 T2=80, read-out 1%", dict(p2=1e-3, T1=100, T2=80, ro=0.01)),
          ("CNOT 1e-4, T1=T2=200us", dict(p2=1e-4, T1=200, T2=200))]

if __name__ == "__main__":
    rows = ["case,model,scheme,k,cnot,p_kept,mean_error,var_ratio,tv"]
    for case, y in (("normal", 5.8), ("outlier", 9.7)):
        g = grid_around(0.5 * (5.0 + y), 2.0, 3, 2.5)
        a, b = gaussian_probs(5.0, 0.51, *g), gaussian_probs(y, 2.0, *g)
        ideal = a * b / np.sum(a * b)
        k = optimal_iterations(np.sum(a * b))
        for scheme, kk, w in (("plain", 0, False), ("amplified", k, False), ("amplified+work", k, True)):
            ops, q = equality_gates(a, b, 3, kk, w)
            runs = [(m, count_cnot(ops), sim(ops, q, 3, **kw)) for m, kw in MODELS]
            routed, pos = line(ops, q)
            for p in (1e-3, 1e-4):
                J = noisy_probs(routed, q, p).reshape((2,) * q).transpose(pos).reshape(8, 8, -1).sum(2)
                runs.append((f"CNOT {'1e-3' if p == 1e-3 else '1e-4'}; line connectivity", count_cnot(routed), J))
            for m, c, J in runs:
                rows.append(f'{case},"{m}",{scheme},{kk},{c},' + ",".join(f"{x:.6f}" for x in stat(J, g, ideal)))
    open(os.path.join(RESULTS, "ext_noise_realistic.csv"), "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))
