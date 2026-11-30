"""Run the complete study. All reported numbers are computed, never mocked."""
from pathlib import Path
import json, time, platform, importlib.metadata, hashlib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import friedmanchisquare, binomtest
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import librosa
from analysis_core import *
from download_data import make_manifest, download, COMMIT

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'

def metrics(y,p):
    return dict(accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,average='macro',zero_division=0)))

def distance_matrix(queries,refs,name):
    result=np.empty((len(queries),len(refs)),dtype=np.float32)
    for i,q in enumerate(queries):
        for j,r in enumerate(refs): result[i,j]=dtw_score(q,r)
        if (i+1)%100==0: print(f'{name}: {i+1}/{len(queries)}',flush=True)
    return result

def run():
    OUT.mkdir(exist_ok=True)
    df=make_manifest()
    if not all((ROOT/p).exists() for p in df.relative_path) or not (OUT/'download_manifest.csv').exists(): download()
    manifest=pd.read_csv(OUT/'download_manifest.csv',dtype={'speaker':str})
    df=df.merge(manifest[['file','sha256']],on='file',validate='one_to_one')
    rng=np.random.default_rng(42)
    speakers=rng.permutation(sorted(df.speaker.unique()))
    splits={s:('train' if i<36 else 'validation' if i<48 else 'test') for i,s in enumerate(speakers)}
    df['split']=df.speaker.map(splits)
    if (OUT/'features.npz').exists() and (OUT/'metadata.csv').exists():
        features,_=read_sequences(OUT/'features.npz')
        df=pd.read_csv(OUT/'metadata.csv',dtype={'speaker':str})
    else:
        features=[]; records=[]; failures=[]
        for i,row in df.iterrows():
            try:
                y,meta=preprocess(ROOT/row.relative_path)
                f=mfcc(y); features.append(f)
                records.append(meta | dict(rms=float(np.sqrt(np.mean(y**2))),
                    zcr=float(np.mean(librosa.feature.zero_crossing_rate(y,frame_length=400,hop_length=160))),
                    centroid=float(np.mean(librosa.feature.spectral_centroid(y=y,sr=SR,n_fft=400,hop_length=160))),
                    frames=len(f)))
            except Exception as e: failures.append(dict(file=row.file,error=str(e)))
            if (i+1)%500==0: print(f'MFCC {i+1}/{len(df)}',flush=True)
        pd.DataFrame(failures,columns=['file','error']).to_csv(OUT/'audio_failures.csv',index=False)
        if failures: raise RuntimeError(f'{len(failures)} files invalid; inspect audio_failures.csv')
        df=pd.concat([df.reset_index(drop=True),pd.DataFrame(records)],axis=1)
        df.to_csv(OUT/'metadata.csv',index=False)
        save_sequences(OUT/'features.npz',features)
    assert len(df)==3000 and len(features)==3000
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not set(df[df.split==a].speaker)&set(df[df.split==b].speaker)
    assert df.groupby(['speaker','digit']).size().eq(5).all()
    # Prevent duplicate byte-identical audio across held-out speaker partitions.
    duplicate_groups=df.groupby('sha256').split.nunique()
    assert duplicate_groups.max()==1, 'Identical audio crosses speaker partitions.'
    train_idx=df.index[df.split=='train'].to_numpy()
    val_idx=df.index[df.split=='validation'].to_numpy()
    test_idx=df.index[df.split=='test'].to_numpy()
    train_frames=np.concatenate([features[i] for i in train_idx])
    mean=train_frames.mean(axis=0); scale=np.maximum(train_frames.std(axis=0),1e-6)
    scaled=[np.ascontiguousarray((f-mean)/scale,dtype=np.float32) for f in features]
    ref_full=df[df.split=='train'].groupby(['speaker','digit'],sort=True).sample(n=1,random_state=42).sort_values(['speaker','digit'])
    ref_idx=ref_full.index.to_numpy(); ref_labels=df.loc[ref_idx,'digit'].to_numpy()
    # Candidate pool is nested, generated exclusively from training speakers.
    half_speakers=set(speakers[:18])
    mask_half=df.loc[ref_idx,'speaker'].isin(half_speakers).to_numpy()
    t0=time.perf_counter()
    valdist=distance_matrix([scaled[i] for i in val_idx],[scaled[i] for i in ref_idx],'Validation DTW')
    tuning=[]
    masks=[mask_half,np.ones(len(ref_idx),dtype=bool)]
    yv=df.loc[val_idx,'digit'].to_numpy()
    for mask in masks:
        pred=ref_labels[mask][valdist[:,mask].argmin(axis=1)]
        tuning.append(dict(n_references=int(mask.sum()),**metrics(yv,pred)))
    tune=pd.DataFrame(tuning).sort_values(['macro_f1','n_references'],ascending=[False,True])
    tune.to_csv(OUT/'validation_tuning.csv',index=False)
    best_n=int(tune.iloc[0].n_references)
    keep=masks[0] if best_n==180 else masks[1]
    refs=ref_idx[keep]; labels=ref_labels[keep]
    save_sequences(OUT/'reference_model.npz',[scaled[i] for i in refs],mean=mean,scale=scale,
        labels=labels,files=df.loc[refs,'file'].to_numpy(dtype='U'),speakers=df.loc[refs,'speaker'].to_numpy(dtype='U'))
    df.loc[refs].to_csv(OUT/'references.csv',index=False)
    # Test is evaluated only after fixing the reference configuration above.
    td=distance_matrix([scaled[i] for i in test_idx],[scaled[i] for i in refs],'Test DTW')
    eu=cdist(np.stack([interpolate(scaled[i]) for i in test_idx]),np.stack([interpolate(scaled[i]) for i in refs]))
    pred_dtw=labels[td.argmin(axis=1)]; pred_eu=labels[eu.argmin(axis=1)]
    yt=df.loc[test_idx,'digit'].to_numpy()
    p=df.loc[test_idx,['file','digit','speaker','relative_path']].copy()
    p['pred_dtw']=pred_dtw;p['pred_euclidean']=pred_eu
    p['nearest_reference']=df.loc[refs[td.argmin(axis=1)],'file'].to_numpy()
    p['dtw_distance']=td.min(axis=1)
    # Gap is a distance margin, not a calibrated probability.
    class_dist=np.stack([td[:,labels==d].min(axis=1) for d in range(10)],axis=1)
    sorted_dist=np.sort(class_dist,axis=1)
    p['distance_margin']=sorted_dist[:,1]-sorted_dist[:,0]
    p.to_csv(OUT/'test_predictions.csv',index=False)
    np.savez_compressed(OUT/'test_distances.npz',dtw=td,euclidean=eu)
    for name,pred in [('dtw',pred_dtw),('euclidean',pred_eu)]:
        pd.DataFrame(confusion_matrix(yt,pred,labels=range(10)),index=range(10),columns=range(10)).to_csv(OUT/f'confusion_{name}.csv')
        pd.DataFrame(classification_report(yt,pred,labels=range(10),output_dict=True,zero_division=0)).T.to_csv(OUT/f'report_{name}.csv')
    # Speaker-cluster bootstrap: each resampled unit includes all that speaker's clips.
    p['correct_dtw']=(yt==pred_dtw);p['correct_euclidean']=(yt==pred_eu)
    speaker_perf=p.groupby('speaker')[['correct_dtw','correct_euclidean']].mean()
    brng=np.random.default_rng(2026)
    boot=speaker_perf.to_numpy()[brng.integers(0,len(speaker_perf),(2000,len(speaker_perf)))].mean(axis=1)
    ci_d=np.quantile(boot[:,0],[.025,.975]);ci_e=np.quantile(boot[:,1],[.025,.975])
    diffci=np.quantile(boot[:,0]-boot[:,1],[.025,.975])
    speaker_perf.to_csv(OUT/'speaker_performance.csv')
    # Descriptive repeated-measures comparison of duration across digits.
    duration=df.pivot_table(index='speaker',columns='digit',values='duration_trimmed',aggfunc='mean')
    fried=friedmanchisquare(*[duration[d].to_numpy() for d in range(10)])
    duration.to_csv(OUT/'duration_speaker_means.csv')
    duration_summary=df.groupby('digit').duration_trimmed.agg(['count','mean','median','std','min','max'])
    duration_summary.to_csv(OUT/'duration_by_digit.csv')
    # Exploratory pairs use training speakers only; same/different class, cross-speaker.
    pairs=[];prng=np.random.default_rng(31)
    for same in [True,False]:
        for _ in range(300):
            i=int(prng.choice(train_idx))
            valid=train_idx[(df.loc[train_idx,'speaker'].to_numpy()!=df.loc[i,'speaker']) &
                ((df.loc[train_idx,'digit'].to_numpy()==df.loc[i,'digit']) if same else (df.loc[train_idx,'digit'].to_numpy()!=df.loc[i,'digit']))]
            j=int(prng.choice(valid))
            pairs.append(dict(file_a=df.loc[i,'file'],file_b=df.loc[j,'file'],same_digit=same,dtw_distance=dtw_score(scaled[i],scaled[j])))
    pd.DataFrame(pairs).to_csv(OUT/'pair_distances.csv',index=False)
    # PCA of MFCC means/std: fit scaling and PCA on training clips only.
    summary=np.stack([np.r_[f.mean(axis=0),f.std(axis=0)] for f in features])
    sc=StandardScaler().fit(summary[train_idx]);pca=PCA(n_components=2,random_state=42).fit(sc.transform(summary[train_idx]))
    coords=pca.transform(sc.transform(summary))
    emb=df[['file','digit','speaker','split']].copy();emb['PC1']=coords[:,0];emb['PC2']=coords[:,1]
    emb.to_csv(OUT/'pca.csv',index=False)
    # Controlled tempo experiment: 60 test clips (one per digit for six test speakers).
    tempo_idx=df[(df.split=='test') & df.speaker.isin(speakers[48:54])].groupby(['speaker','digit']).sample(n=1,random_state=7).index
    tempos=[]
    for rate in [.8,1.,1.2]:
        for idx in tempo_idx:
            y,_=preprocess(ROOT/df.loc[idx,'relative_path'])
            f=scaled[idx] if rate==1 else (mfcc(librosa.effects.time_stretch(y=y,rate=rate,n_fft=400,hop_length=160))-mean)/scale
            ds=np.array([dtw_score(f,scaled[r]) for r in refs])
            tempos.append(dict(file=df.loc[idx,'file'],speaker=df.loc[idx,'speaker'],digit=int(df.loc[idx,'digit']),rate=rate,pred=int(labels[ds.argmin()])))
        print(f'Tempo {rate} done',flush=True)
    tempo=pd.DataFrame(tempos);tempo['correct']=tempo.digit==tempo.pred
    tempo.to_csv(OUT/'tempo_predictions.csv',index=False)
    tempo.groupby('rate').correct.agg(['mean','count']).to_csv(OUT/'tempo_summary.csv')
    cm=confusion_matrix(yt,pred_dtw,labels=range(10));np.fill_diagonal(cm,0)
    wrong=np.unravel_index(cm.argmax(),cm.shape)
    summary_result=dict(n_recordings=len(df),n_speakers=df.speaker.nunique(),n_classes=10,
        n_train=len(train_idx),n_validation=len(val_idx),n_test=len(test_idx),n_references=best_n,
        dtw=metrics(yt,pred_dtw),euclidean=metrics(yt,pred_eu),
        dtw_accuracy_ci=ci_d.tolist(),euclidean_accuracy_ci=ci_e.tolist(),
        accuracy_difference=float(np.mean(yt==pred_dtw)-np.mean(yt==pred_eu)),difference_ci=diffci.tolist(),
        duration_friedman=dict(statistic=float(fried.statistic),p_value=float(fried.pvalue),kendall_w=float(fried.statistic/(60*9))),
        most_confused=dict(actual=int(wrong[0]),predicted=int(wrong[1]),count=int(cm[wrong])),
        pca_variance=pca.explained_variance_ratio_.tolist(),
        source_commit=COMMIT,source='Original AudioMNIST repository; subset of the corpus linked on Kaggle',
        duration_mean=float(df.duration_trimmed.mean()),duplicate_files=int(df.sha256.duplicated().sum()),
        compute_seconds=time.perf_counter()-t0,
        environment={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','librosa','numba','soundfile']})
    (OUT/'summary.json').write_text(json.dumps(summary_result,indent=2))
    print(json.dumps(summary_result,indent=2),flush=True)
    return summary_result

if __name__=='__main__': run()
