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
# v1 Kaggle submission 60465047 public CASS 0.16741, 4.21s notebook compute.
# v2 failed before submission due to variable lag column. v3 fixed schema, added season smoothing and calendar.
# v3 stopped on schema check for calendar feature, v4 stable names for both weeks variables
# rolling origin backtest. P only used for scoring. Future normals use earlier years only.
from lightgbm import LGBMRegressor,LGBMClassifier
import joblib
dept=codes.astype(int)//1000
def group_mean(a):
    return pd.Series(a).groupby(dept).transform("mean").values
weather={k:d[k].to_numpy(float).reshape(-1,n) for k in ['PREC_MEAN','PREC_MAX_DIA','DIAS_LLUVIA_FUERTE','TMED_MEAN','HSUELO_SUP_MEAN','HR_MEAN','VIENTO_MEAN','ALTITUD_CELDA_M','N_EMERGENCIAS']}
# Historical climate similarity, fixed at end of 2010 before first training origin.
from scipy.spatial.distance import cdist
M=np.hstack([weather[k][:48].T for k in ('PREC_MEAN','HR_MEAN','TMED_MEAN','HSUELO_SUP_MEAN')])
M=(M-M.mean(0))/(M.std(0)+1e-5)
dist=cdist(M,M,'sqeuclidean')/M.shape[1]+.3*(dept[:,None]!=dept)
np.fill_diagonal(dist,np.inf)
nn=np.argsort(dist,axis=1)[:,:15]
prior={k:d[k].to_numpy(float).reshape(-1,n) for k in ['Respiratorias','Digestivas_Hidricas','N_INUNDACION','N_MOVIMIENTO_EN_MASA','N_VENDAVAL','N_GRANIZADA','N_CRECIENTE_O_CRECIENTE_SUBITA','N_AVENIDA_TORRENCIAL']}
def snapshot(t,h,j):
    a=Y[:t+1,:,j]
    if j<2:a=np.log1p(a)
    F={'lead':np.full(n,h),'month':np.full(n,(t+h)%12+1),'dept':dept}
    hist=a[(t+h)%12::12]
    for k in [0,1,2,3,5,11,12]:
        F['lag'+str(k)]=a[-1-k]
    F['prior_target_month']=a[-13+h]
    for w in [3,6,12,24,60,180]:
        F['avg'+str(w)]=np.nanmean(a[-w:],0)
    F['season']=np.nanmean(hist,0)
    F['recentseason']=np.nanmean(hist[-5:],0)
    F['sd']=np.nanstd(a[-36:],0)
    F['peak']=np.nanmax(a[-12:],0)
    F['trend']=a[-1]-F['avg12']
    F['delta']=a[-1]-a[-2]
    F['season_change']=F['season']-np.nanmean(a[t%12::12],0)
    for k in ['lag0','avg3','avg12','trend','season_change','delta']:
        F['dept_'+k]=group_mean(F[k])
    for q in range(5):
        if q!=j:F['other'+str(q)]=np.nanmean(Y[t-35:t+1,:,q],0)
    for k,W in weather.items():
        F[k]=W[t]
        if k!='ALTITUD_CELDA_M':
            F[k+'_3']=W[t-2:t+1].mean(0)
            F[k+'_annual']=W[t-35:t+1].mean(0)
            F[k+'_future_normal']=W[(t+h)%12:t+1:12].mean(0)
    # Only calendar arithmetic and supplied history. No future measurements.
    for off in [0,h]:
        date=pd.Timestamp(2007+(t+off)//12,(t+off)%12+1,1)
        F['weeks_issue' if off==0 else 'weeks_target']=np.full(n,len(pd.date_range(date,date+pd.offsets.MonthEnd(0),freq='W-WED')))
    F['spring']=np.full(n,t%12==2)
    F['active']=(a[-60:]>0).mean(0)
    F['recency']=np.where((a>0).any(0),np.argmax(a[::-1]>0,axis=0),240)
    F['peak60']=np.nanmax(a[-60:],0)
    F['quarter_signal']=F['avg3']-F['avg12']
    F['baseline_shift']=F['avg12']-F['avg60']
    for k in ['avg60','season','quarter_signal','baseline_shift','active']:
        F['regional_'+k]=group_mean(F[k])
    for key in ['PREC_MEAN','TMED_MEAN','HSUELO_SUP_MEAN','HR_MEAN']:
        M=weather[key]
        F[key+'_anom']=M[t]-M[t%12:t+1:12].mean(0)
        F[key+'_change']=F[key+'_future_normal']-M[t%12:t+1:12].mean(0)
    if j>=2:
        near=np.concatenate([a[m:t+1:12] for m in [(t+h+i)%12 for i in [-1,0,1]]])
        F['smooth']=(near.sum(0)+6*F['avg60'])/(len(near)+6)
        F['dept_smooth']=group_mean(F['smooth'])
        F['adjust']=F['smooth']-F['avg60']
    for k in ['lag0','avg3','avg12','avg60','trend','season_change','delta']:
        F['peer_'+k]=np.nanmean(F[k][nn],1)
    for k,M in prior.items():
        F[k+'_level']=np.nanmean(M[t-35:t+1],0)
    if j<2:
        F['seen']=np.log1p(np.nanmean(Y[t-11:t+1,:,j],0))
        F['season_log']=np.log1p(np.nanmean(Y[(t+h)%12:t+1:12,:,j],0))
        F['change_3']=F['avg3']-np.nanmean(a[-6:-3],0)
        F['relative']=a[-1]-F['peer_lag0']
        F['prop']=np.nanmean(a[-3:],0)-np.nanmean(a[-15:-12],0)
        F['peer_prop']=np.nanmean(F['prop'][nn],1)
    else:
        F['annual_rate']=a.mean(0)
        F['annual_neighbor']=F['annual_rate'][nn].mean(1)
        F['expected']=F['annual_rate']*(.02+F['dept_smooth'])/(.02+group_mean(F['annual_rate']))
        F['all_disasters']=Y[:t+1,:,2:].sum(2).mean(0)
        F['peer_prior']=F['smooth'][nn].mean(1)
        F['region_activity']=group_mean(F['annual_rate'])
        F['recent_peer']=F['peer_avg3']-F['peer_avg60']
    return pd.DataFrame(F).astype('float32')

import joblib
from scipy.stats import rankdata
pred,alt,cat,lead,seed=joblib.load(next(Path('/kaggle/input').rglob('forecasts.joblib')))
dept=codes.astype(int)//1000
rows=[];checks=[]
base={}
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
        base[y,h]=conservative
    history.append(fold)

# V9. Historical water balance proxies. Each ranking group is one forecast origin and horizon.
from lightgbm import LGBMRanker
trials={m:{k:v.copy() for k,v in base.items()} for m in ['wet','ranking','both']}
for j in range(2,5):
    chunks=[];labels=[];dates=[]
    for t in range(48,219):
        for h in ([1,2,3] if t%12==2 else [1+(t+t//12)%3]):
            if t+h>=219 and t!=218:continue
            x=snapshot(t,h,j)
            for k in ['PREC_MEAN','PREC_MAX_DIA','DIAS_LLUVIA_FUERTE','HSUELO_SUP_MEAN','VIENTO_MEAN']:
                M=weather[k]
                past=np.array([M[q-2:q+1].mean(0) for q in range(t-12,1,-12)])
                z=(M[t-2:t+1].mean(0)-past.mean(0))/(past.std(0)+.001)
                x[k+'_wet']=z.clip(-5,5)
                x[k+'_zone']=np.nanmean(z.clip(-5,5)[nn],1)
            x['saturation']=x.PREC_MEAN_wet*x.HSUELO_SUP_MEAN_wet
            x['exposed']=x.smooth*x.PREC_MEAN_future_normal
            x['cross_event']=Y[t-2:t+1,:,2:].sum((0,2))
            x['cluster']=np.mean(x.cross_event.values[nn]>0,1)
            x['prior_events']=np.sum(Y[t-11:t+1,:,j],0)
            chunks.append(x)
            labels.append(Y[t+h,:,j] if t+h<219 else np.full(n,np.nan))
            dates.append((t,h))
    X=pd.concat(chunks,ignore_index=True);A=np.concatenate(labels)
    T,H=np.repeat(np.array(dates),n,axis=0).T
    for y in range(2021,2026):
        t=(y-2007)*12+2
        ok=T+H<=t
        assert np.isfinite(A[ok]).all()
        params=dict(n_estimators=65,num_leaves=10,min_child_samples=140,learning_rate=.06,colsample_bytree=.72,reg_lambda=7,max_bin=63,n_jobs=4,random_state=42,verbosity=-1)
        clf=LGBMClassifier(**params).fit(X.loc[ok],A[ok])
        rank=LGBMRanker(**params,objective='lambdarank',lambdarank_truncation_level=70).fit(X.loc[ok],A[ok].astype(int),group=[n]*(ok.sum()//n))
        for h in range(1,4):
            Z=X.loc[(T==t)&(H==h)]
            p=base[y,h][:,j]
            a=clf.predict_proba(Z)[:,1]
            b=np.empty_like(p)
            b[np.argsort(rank.predict(Z))]=np.sort(p)
            for m,z in zip(trials,[.6*p+.4*a,.8*p+.2*b,.6*p+.25*a+.15*b]):
                trials[m][y,h][:,j]=z
        if y==2025:joblib.dump((clf,rank),ids[j]+'wet.joblib')
        print(j,y,time.time()-start,flush=True)
joblib.dump(trials,'variants.joblib')
out={m:[] for m in ['current']+list(trials)}
for (y,h),p in base.items():
    t=(y-2007)*12+2
    c=np.nanmean(Y[2+h:t+1:12],axis=0)
    for m in out:
        v=p if m=='current' else trials[m][y,h]
        if y<2025:
            rows.extend(score(y,h,v,c,Y[t+h],m))
            order=np.lexsort((codes,Y[:t+1,:,2:].sum((0,2)),dept))
            for r in range(12):
                rng=np.random.default_rng(r+2026)
                ix=order[np.argsort((np.arange(n)//10)*10+rng.random(n))]
                ix=ix[np.arange(n)%10<7]
                checks.extend([[r]+row for row in score(y,h,v,c,Y[t+h],m,ix)])
        else:out[m].append(frame(v,h))
finish(rows,out)
log=pd.read_csv('experiment_log.csv')
print(log.groupby(['target','model']).skill.mean().unstack().to_string())
print(log.groupby(['year','model']).contribution.sum().unstack().mean())
B=pd.DataFrame(checks,columns=['rep','year','h','id','method','skill','weight'])
B.to_csv('subset_checks.csv',index=False)
B['weighted']=B.skill*B.weight
G=B.groupby(['rep','year','method'])
V=(G.weighted.sum()/G.weight.sum()).unstack()
print('subset mean',V.mean().round(6).to_dict(),'wins',V.gt(V.current,axis=0).sum().to_dict())
print('fold CASS',log.groupby(['year','model']).contribution.sum().unstack().round(6).to_string())
print('runtime',time.time()-start)
