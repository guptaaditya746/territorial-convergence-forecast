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
years=range(2021,2026)
pred={(y,h):np.zeros((n,5)) for y in years for h in range(1,4)}
from catboost import CatBoostRegressor,CatBoostClassifier
cat,lead,seed=[{k:np.zeros_like(v) for k,v in pred.items()} for _ in range(3)]
alt={k:np.zeros_like(v) for k,v in pred.items()}
for j in range(5):
    chunks=[];labels=[];dates=[]
    for t in range(48,219):
        for h in ([1,2,3] if t%12==2 else [1+(t+(t//12))%3]):
            if t+h>=219:continue
            chunks.append(snapshot(t,h,j))
            labels.append(Y[t+h,:,j])
            dates.append(np.full(n,t+h))
    X=pd.concat(chunks,ignore_index=True);A=np.concatenate(labels);D=np.concatenate(dates)
    for y in years:
        t=(y-2007)*12+2
        ok=(D<=t)&np.isfinite(A)
        # Single standard fit plus alternative disease residual / regularized rare event fit
        Z=pd.concat([snapshot(t,h,j) for h in (1,2,3)],ignore_index=True)
        assert X.columns.equals(Z.columns)
        for rep in [0,1]:
            model=(LGBMRegressor if j<2 else LGBMClassifier)(n_estimators=(110 if j<2 else 75) if not rep else (145 if j<2 else 105),num_leaves=15 if not rep else 10,min_child_samples=120 if not rep else 180,learning_rate=.065 if not rep else .045,colsample_bytree=.8 if not rep else .65,reg_lambda=4 if not rep else 7,max_bin=95,n_jobs=4,random_state=42+rep,verbosity=-1)
            def offset(x):return (.7*x.lag0.fillna(x.avg3)+.3*x.avg3).to_numpy()*rep
            model.fit(X.loc[ok],np.log1p(A[ok])-offset(X.loc[ok]) if j<2 else A[ok])
            p=np.expm1(model.predict(Z)+offset(Z)).clip(0) if j<2 else model.predict_proba(Z)[:,1]
            for h in (1,2,3):
                (alt if rep else pred)[y,h][:,j]=p[(h-1)*n:h*n]
            if y==2025:joblib.dump(model,ids[j]+str(rep)+'.joblib')
        # Fixed test: independent CatBoost and horizon-specific shallow trees
        def put(store,model,mask,z,block,name):
            model.fit(X.loc[mask],np.log1p(A[mask]) if j<2 else A[mask])
            val=np.maximum(0,np.expm1(model.predict(z))) if j<2 else model.predict_proba(z)[:,1]
            for i,k in enumerate(block):store[y,k][:,j]=val[i*n:(i+1)*n]
            if y==2025:joblib.dump(model,ids[j]+name+'.joblib')
        cb=(CatBoostRegressor if j<2 else CatBoostClassifier)(iterations=155,learning_rate=.085,depth=6,l2_leaf_reg=6,random_seed=324,verbose=False,thread_count=4,border_count=64,allow_writing_files=False)
        put(cat,cb,ok,Z,[1,2,3],'cat')
        def trees(r):
            return (LGBMRegressor if j<2 else LGBMClassifier)(n_estimators=90 if j<2 else 65,num_leaves=12,min_child_samples=100,reg_lambda=4,max_bin=63,learning_rate=.08,n_jobs=4,random_state=r,colsample_bytree=.72,subsample=.85,subsample_freq=1,verbosity=-1)
        for k in (1,2,3):
            put(lead,trees(123+k),ok&(X.lead.values==k),Z.iloc[(k-1)*n:k*n],[k],'lead'+str(k))
        put(seed,trees(907),ok,Z,[1,2,3],'seed')
    print(ids[j],time.time()-start,flush=True)
rows=[];out={m:[] for m in ['v6','catmix','horizon','multi','hazard','combined']}
joblib.dump((pred,alt,cat,lead,seed),'forecasts.joblib')
checks=[]
for (y,h),p in pred.items():
    t=(y-2007)*12+2
    c=np.nanmean(Y[2+h:t+1:12],axis=0)
    b=c.copy();b[:,:2]=Y[t,:,:2]
    mix=p*.8+b*.2
    a=alt[y,h]
    ens=.5*(p+a)
    ens[:,:2]=np.expm1(.5*(np.log1p(p[:,:2])+np.log1p(a[:,:2])))
    reg=ens.copy()
    reg[:,0]=.8*ens[:,0]+.2*b[:,0]
    reg[:,2:]=.85*ens[:,2:]+.15*c[:,2:]
    def combine(q,alpha):
        v=(1-alpha)*reg+alpha*q
        v[:,:2]=np.expm1((1-alpha)*np.log1p(reg[:,:2])+alpha*np.log1p(q[:,:2]))
        return v
    C,L,S=cat[y,h],lead[y,h],seed[y,h]
    pool=combine(.5*C+.25*L+.25*S,.55)
    hazard=reg.copy();hazard[:,2:]=pool[:,2:]
    for m,v in zip(out,[reg,combine(C,.4),combine(L,.3),combine(S,.33),hazard,pool]):
        if y<2025:
            rows.extend(score(y,h,v,c,Y[t+h],m))
            # Fixed 70% subsets for all horizons. Interleave within department by prior activity.
            order=np.lexsort((codes,Y[:t+1,:,2:].sum((0,2)),dept))
            for r in range(12):
                rng=np.random.default_rng(r+2026)
                ix=order[np.argsort((np.arange(n)//10)*10+rng.random(n))]
                ix=ix[np.arange(n)%10<7]
                rr=score(y,h,v,c,Y[t+h],m,ix)
                checks.extend([[r]+row for row in rr])
        else:out[m].append(frame(v,h))
finish(rows,out)
log=pd.read_csv('experiment_log.csv')
print(log.groupby(['target','model']).skill.mean().unstack().to_string())
print(log.groupby(['year','model']).contribution.sum().unstack().mean())
pd.DataFrame([[6,"regularized",60465422,.26673,264.95,"CV .251071. Climate peers, improved 4/4 folds"],[5,"regularized",60465261,.26372,130.68,"CV .243014. Small gains in 2/4 folds, regularized residual ensemble"],[1,'baseline',60465047,.16741,4.21,'persistence and climatology'],[4,'blend',60465160,.26127,74.29,'80% gbm + 20% baseline, CV .241655'] ],columns=['version','method','id','public','seconds','notes']).to_csv('submissions.csv',index=False)

B=pd.DataFrame(checks,columns=['rep','year','h','id','method','skill','weight'])
B.to_csv('subset_checks.csv',index=False)
B['weighted']=B.skill*B.weight
G=B.groupby(['rep','year','method'])
V=(G.weighted.sum()/G.weight.sum()).unstack()
print('subset mean',V.mean().round(6).to_dict(),'wins',V.gt(V.v6,axis=0).sum().to_dict())
print('fold CASS',log.groupby(['year','model']).contribution.sum().unstack().round(6).to_string())
print('runtime',time.time()-start)
