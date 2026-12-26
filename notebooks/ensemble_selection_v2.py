import numpy as np,pandas as pd,os,time,psutil,json
from pathlib import Path
from sklearn.metrics import average_precision_score
start=time.time()
root=next(p.parent for p in Path('/kaggle/input').rglob('train.csv') if (p.parent/'municipality_reference.csv').exists())
d=pd.read_csv(root/'train.csv')
s=pd.read_csv(root/'sample_submission.csv')
test=pd.read_csv(root/'test.csv')
print('resources',os.cpu_count(),psutil.virtual_memory().total/1e9,'GB',d.shape,test.shape,s.shape,flush=True)
print(d.isna().sum().loc[lambda z:z>0].to_dict(),flush=True)
targets=['ENF_DENGUE','ENF_MALARIA','H1_INUNDACION_OCURRE','H2_MOV_MASA_OCURRE','H3_VENDAVAL_GRANIZO_OCURRE']
ids=['g1','g2','h1','h2','h3']
d=d.sort_values(['year','month','dane_code'])
assert not d.duplicated(['year','month','dane_code']).any()
codes=d.dane_code.unique()
n=len(codes)
assert n==1121 and (d.dane_code.values.reshape(-1,n)==codes).all()
assert d.year.min()==2007 and len(d)==219*n
Y=d[targets].to_numpy(float).reshape(-1,n,5)
P=d.POBLACION_DANE.to_numpy(float).reshape(-1,n)
def score(y,h,pred,clim,actual,method,ix=slice(None)):
    pred,clim,actual=pred[ix],clim[ix],actual[ix]
    rows=[]
    for j in range(5):
        a,b,c=actual[:,j],pred[:,j],clim[:,j]
        if j<2:
            w=np.sqrt(P[(y-2007)*12+2][ix])
            def err(v):return np.sqrt(np.average((np.log1p(a)-np.log1p(v))**2,weights=w))
            skill=1-err(b)/err(c)
        else:
            if not a.sum():continue
            ref=average_precision_score(a,c)
            skill=(average_precision_score(a,b)-ref)/(1-ref)
        rows.append([y,h,ids[j],method,skill,(.235 if j<2 else .53/3)*[.30,.35,.35][h-1]])
    return rows
def finish(rows,out):
    log=pd.DataFrame(rows,columns=['year','lead','target','model','skill','weight'])
    log['contribution']=log.skill*log.weight
    report=log.groupby(['year','model']).contribution.sum()/log.groupby(['year','model']).weight.sum()
    print(report.unstack().round(5),flush=True)
    log['seconds']=time.time()-start
    log.to_csv('experiment_log.csv',index=False)
    for method,frames in out.items():
        z=pd.concat(frames).stack().rename('prediction').reset_index()
        z.columns=['lead_months','dane_code','target_id','prediction']
        f=s.drop(columns='prediction').merge(z,how='left',validate='1:1')
        assert len(f)==16815 and f.row_id.is_unique and np.isfinite(f.prediction).all() and f.prediction.min()>=0 and f.loc[f.target_id.str.startswith('h'),'prediction'].max()<=1
        f[['row_id','prediction']].to_csv(method+'.csv',index=False)
    print('seconds',time.time()-start,flush=True)
def frame(b,h):
    return pd.DataFrame(b,index=pd.MultiIndex.from_product([[h],codes]),columns=ids)
# Input is the private rolling forecasts notebook V7. No 2025 outcomes used.
import joblib
from scipy.stats import rankdata
pred,alt,cat,lead,seed=joblib.load(next(Path('/kaggle/input').rglob('forecasts.joblib')))
dept=codes.astype(int)//1000
rows=[];checks=[]
out={m:[] for m in ['v6','historical','conservative','specialist','horizon']}
# Choose a single weight for each task using only completed prior backtests.
# Coarse grid, shrink halfway to equal weight for stability.
grid=np.array([0.,.25,.5,.75,1.])
history=[]
weights=[]
for y in range(2021,2026):
    t=(y-2007)*12+2
    w=np.zeros(5,int) if not history else np.argmax(np.mean(history,axis=0),axis=0)
    weights.append([y,*w])
    fold=np.zeros((6,5))
    for h in (1,2,3):
        c=np.nanmean(Y[2+h:t+1:12],axis=0)
        a,p,C,L,S=[z[y,h] for z in [alt,pred,cat,lead,seed]]
        reg=.5*(p+a)
        reg[:,:2]=np.expm1(.5*(np.log1p(p[:,:2])+np.log1p(a[:,:2])))
        reg[:,0]=.8*reg[:,0]+.2*Y[t,:,0]
        reg[:,2:]=.85*reg[:,2:]+.15*c[:,2:]
        def blend(x,z,f):
            v=(1-f)*x+f*z
            v[:,:2]=np.expm1((1-f)*np.log1p(x[:,:2])+f*np.log1p(z[:,:2]))
            return v
        pool=blend(reg,.5*C+.25*L+.25*S,.55)
        # Rank aggregation mapped to pooled probability distribution.
        ranks=pool.copy()
        for j in [2,3,4]:
            z=sum(k*rankdata(v[:,j]) for k,v in zip([.45,.275,.1375,.1375],[reg,C,L,S]))
            ranks[np.argsort(z),j]=np.sort(pool[:,j])
        other=blend(C,blend(L,S,.5),.5)
        horizon=blend(reg,L,.30)
        candidates=[reg,blend(reg,C,.4),horizon,pool,ranks,blend(reg,S,.33)]
        if y<2025:
            for i,v in enumerate(candidates):
                for _,_,tag,_,skill,wt in score(y,h,v,c,Y[t+h],'grid'):
                    fold[i,ids.index(tag)]+=skill*wt
        historical=np.column_stack([candidates[k][:,j] for j,k in enumerate(w)])
        conservative=blend(reg,historical,.50)
        # exploratory full-fold design; reused years, cannot infer unbiased performance
        specialist=reg.copy()
        specialist[:,[0,2]]=candidates[1][:,[0,2]]
        specialist[:,4]=horizon[:,4]
        for m,v in zip(out,[reg,historical,conservative,specialist,horizon]):
            if y<2025:
                rows.extend(score(y,h,v,c,Y[t+h],m))
                order=np.lexsort((codes,Y[:t+1,:,2:].sum((0,2)),dept))
                for r in range(12):
                    rng=np.random.default_rng(r+2026)
                    ix=order[np.argsort((np.arange(n)//10)*10+rng.random(n))]
                    ix=ix[np.arange(n)%10<7]
                    checks.extend([[r]+row for row in score(y,h,v,c,Y[t+h],m,ix)])
            else:out[m].append(frame(v,h))
    history.append(fold)
print('expanding weights',weights)
pd.DataFrame(weights,columns=['year']+ids).to_csv('weights.csv',index=False)
finish(rows,out)
log=pd.read_csv('experiment_log.csv')
print(log.groupby(['target','model']).skill.mean().unstack().to_string())
print(log.groupby(['year','model']).contribution.sum().unstack().mean())
B=pd.DataFrame(checks,columns=['rep','year','h','id','method','skill','weight'])
B.to_csv('subset_checks.csv',index=False)
B['weighted']=B.skill*B.weight
G=B.groupby(['rep','year','method'])
V=(G.weighted.sum()/G.weight.sum()).unstack()
print('subset mean',V.mean().round(6).to_dict(),'wins',V.gt(V.v6,axis=0).sum().to_dict())
print('fold CASS',log.groupby(['year','model']).contribution.sum().unstack().round(6).to_string())
print('runtime',time.time()-start)
