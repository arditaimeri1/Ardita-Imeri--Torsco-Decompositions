GRAPH = 'data/spoc3/torso/easy.gr'
import heapq, random
E=[tuple(map(int,l.split())) for l in open(GRAPH) if l.strip()]
n=max(max(e) for e in E)+1
G=[set() for _ in range(n)]
for a,b in E:
    if a!=b: G[a].add(b); G[b].add(a)

def torso(inP):
    T={v:set(u for u in G[v] if not inP[u]) for v in range(n) if not inP[v]}
    seen=[False]*n
    for s in range(n):
        if inP[s] and not seen[s]:
            st=[s]; seen[s]=True; B=set()
            while st:
                x=st.pop()
                for u in G[x]:
                    if inP[u]:
                        if not seen[u]: seen[u]=True; st.append(u)
                    else: B.add(u)
            for a in B: T[a]|=B
            for a in B: T[a].discard(a)
    return T

def elim_order(T,f,rng=None):
    # min-degree (tie: min-fill); kthen rendin ose None nese shkalla > f
    T={v:set(s) for v,s in T.items()}
    h=[(len(s),v) for v,s in T.items()]; heapq.heapify(h)
    order=[]
    while h:
        d,v=heapq.heappop(h)
        if v not in T or len(T[v])!=d: continue
        if d>f: return None
        # tie-break: shiko kandidate me te njejten shkalle
        cands=[v]
        while h and h[0][0]==d and len(cands)<8:
            d2,w=heapq.heappop(h)
            if w in T and len(T[w])==d2: cands.append(w)
        if len(cands)>1:
            def fill(x):
                N=list(T[x]); c=0
                for i in range(len(N)):
                    Ti=T[N[i]]
                    for j in range(i+1,len(N)):
                        if N[j] not in Ti: c+=1
                return c
            if rng: rng.shuffle(cands)
            cands.sort(key=fill)
            v=cands[0]
            for w in cands[1:]: heapq.heappush(h,(len(T[w]),w))
        N=T.pop(v)
        for a in N:
            T[a]|=N; T[a].discard(a); T[a].discard(v)
            heapq.heappush(h,(len(T[a]),a))
        order.append(v)
    return order

def prefix_order(inP):
    # elimino P me min-degree brenda P (ne grafin e plote)
    A=[set(s) for s in G]; alive=[True]*n
    h=[(len(A[v]),v) for v in range(n) if inP[v]]; heapq.heapify(h)
    order=[]; left=sum(inP)
    while left:
        d,v=heapq.heappop(h)
        if not alive[v] or len(A[v])!=d: continue
        N=A[v]
        for a in N:
            A[a]|=N; A[a].discard(a); A[a].discard(v)
            if inP[a] and alive[a]: heapq.heappush(h,(len(A[a]),a))
        A[v]=set(); alive[v]=False; order.append(v); left-=1
    return order

def fitness(perm,t):
    A=[set(s) for s in G]; mx=0
    for s,v in enumerate(perm):
        N=A[v]; d=len(N)
        if s>=t and d>mx: mx=d
        if d>500: return 501
        for a in N:
            A[a]|=N; A[a].discard(a); A[a].discard(v)
        A[v]=set()
    return mx

def fillc(T,x):
    N=list(T[x]); c=0
    for i in range(len(N)):
        Ti=T[N[i]]
        for j in range(i+1,len(N)):
            if N[j] not in Ti: c+=1
    return c

def elim_minfill(T,f,rng=None,noise=0.0):
    T={v:set(s) for v,s in T.items()}
    F={v:fillc(T,v) for v in T}
    order=[]
    while T:
        best=None
        for v in T:
            d=len(T[v])
            if d>f: continue
            k=(F[v]+(rng.random()*noise if rng else 0),d)
            if best is None or k<best[0]: best=(k,v)
        if best is None: return None
        v=best[1]; N=T.pop(v); del F[v]
        for a in N:
            T[a]|=N; T[a].discard(a); T[a].discard(v)
        dirty=set(N)
        for a in N: dirty|=T[a]
        for a in dirty: F[a]=fillc(T,a)
        order.append(v)
    return order

def width_of(T,order):
    A={v:set(s) for v,s in T.items()}; mx=0
    for v in order:
        N=A.pop(v); mx=max(mx,len(N))
        for a in N: A[a]|=N; A[a].discard(a); A[a].discard(v)
    return mx

def width_cap(T,order,f):
    A={v:set(s) for v,s in T.items()}
    for v in order:
        N=A.pop(v)
        if len(N)>f: return False
        for a in N: A[a]|=N; A[a].discard(a); A[a].discard(v)
    return True

def improve(perm,t,f,rng,tlimit=60,npos=6):
    import time
    t0=time.time()
    inP=[False]*n
    for v in perm[:t]: inP[v]=True
    S=list(perm[t:])
    moved=0; changed=True
    while changed and time.time()-t0<tlimit:
        changed=False
        P=[v for v in range(n) if inP[v]]
        # prefero kulmet ne kufi me S
        rng.shuffle(P)
        P.sort(key=lambda v: -sum(1 for u in G[v] if not inP[u]))
        for x in P:
            if time.time()-t0>tlimit: break
            inP[x]=False
            T=torso(inP)
            pos={0,len(S)}
            # pozicione afer fqinjeve ne torso
            idx={v:i for i,v in enumerate(S)}
            nb=[idx[u] for u in T[x] if u in idx]
            if nb: pos|={min(nb),max(nb)+1}
            while len(pos)<min(npos,len(S)+1): pos.add(rng.randrange(len(S)+1))
            ok=False
            for j in sorted(pos):
                cand=S[:j]+[x]+S[j:]
                if width_cap(T,cand,f):
                    S=cand; ok=True; break
            if ok:
                moved+=1; changed=True
            else:
                inP[x]=True
    Pord=prefix_order(inP)
    return Pord+S, len(Pord), moved
