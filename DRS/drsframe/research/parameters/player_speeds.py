import numpy as np, glob, pandas as pd
rows=[]
for p in sorted(glob.glob('/home/claude/cache_air/*_frames.npz')):
    z=np.load(p); pos=z['pos']; fr=z['frame']
    step=np.linalg.norm(pos[1:]-pos[:-1],axis=-1)/0.1          # velocita' istantanea
    cons=((fr[1:]-fr[:-1])==1)[:,None]
    bad=(step>12)|~cons                                        # salti impossibili
    # velocita' sostenuta su 1 s: spostamento in 10 frame / 1 s, solo se nessun salto nella finestra
    disp=np.linalg.norm(pos[10:]-pos[:-10],axis=-1)/1.0
    badw=np.lib.stride_tricks.sliding_window_view(bad,10,axis=0).any(-1)[:len(disp)]
    disp=np.where(badw,np.nan,disp)
    for j in range(pos.shape[1]):
        d=disp[:,j]; d=d[~np.isnan(d)]
        if len(d)<20000: continue
        rows.append(dict(v1s_max=np.max(d),v1s_p999=np.percentile(d,99.9),v1s_p99=np.percentile(d,99)))
d=pd.DataFrame(rows)
print('giocatori-partita',len(d)); print(d.describe(percentiles=[.1,.25,.5,.75,.9]).round(2))
