"""AudioAtlas: shared, deterministic audio preprocessing and DTW implementation."""
from pathlib import Path
from math import gcd
import io
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import resample_poly
from scipy.spatial.distance import cdist
from numba import njit

SR = 16000

def preprocess(source):
    if hasattr(source, 'seek'): source.seek(0)
    info = sf.info(source)
    if hasattr(source, 'seek'): source.seek(0)
    y, sr = sf.read(source, dtype='float32', always_2d=True)
    if len(y) == 0 or not np.isfinite(y).all():
        raise ValueError('Audio kosong atau mengandung nilai tidak valid.')
    if len(y)/sr > 10:
        raise ValueError('Gunakan satu angka dengan durasi maksimal 10 detik.')
    raw_peak = float(np.max(np.abs(y)))
    y = y.mean(axis=1)
    original_duration = len(y)/sr
    if sr != SR:
        g = gcd(int(sr), SR)
        y = resample_poly(y, SR//g, int(sr)//g).astype('float32')
    if np.max(np.abs(y)) < 1e-6:
        raise ValueError('Audio hening; tidak ada ucapan yang dapat dianalisis.')
    y, _ = librosa.effects.trim(y, top_db=30, frame_length=400, hop_length=160)
    if len(y) < 400: raise ValueError('Ucapan terlalu pendek (kurang dari 25 ms).')
    y = y / max(float(np.max(np.abs(y))), 1e-8)
    return y.astype('float32'), dict(duration_original=original_duration,
        duration_trimmed=len(y)/SR, original_sr=int(sr), original_channels=int(info.channels),
        raw_peak=raw_peak)

def mfcc(y):
    # 25 ms Hann window; 10 ms hop; no zero-padding at the boundaries.
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, n_mels=40,
        n_fft=400, win_length=400, hop_length=160, center=False,
        fmin=20, fmax=7600)
    return np.ascontiguousarray(m.T, dtype=np.float32)

@njit(cache=True)
def _dtw_cost(cost):
    """Minimum cumulative-cost path; normalize by that path's length.

    Ties prefer diagonal, then vertical, then horizontal. This is not the
    globally minimum average-cost path: normalization follows path finding.
    """
    n,m = cost.shape
    prev = np.full(m+1, np.inf)
    prevlen = np.zeros(m+1, dtype=np.int64)
    prev[0] = 0.0
    for i in range(n):
        cur = np.full(m+1, np.inf)
        curlen = np.zeros(m+1, dtype=np.int64)
        for j in range(m):
            best = prev[j]; length = prevlen[j]
            if prev[j+1] < best: best = prev[j+1]; length = prevlen[j+1]
            if cur[j] < best: best = cur[j]; length = curlen[j]
            cur[j+1] = cost[i,j] + best
            curlen[j+1] = length + 1
        prev = cur; prevlen = curlen
    return prev[m] / prevlen[m]

def dtw_score(a,b):
    return float(_dtw_cost(cdist(a,b,metric='euclidean')))

def dtw_alignment(a,b):
    cost = cdist(a,b)
    n,m=cost.shape
    D=np.full((n+1,m+1),np.inf); D[0,0]=0
    for i in range(n):
        for j in range(m): D[i+1,j+1]=cost[i,j]+min(D[i,j],D[i,j+1],D[i+1,j])
    i,j=n,m; path=[]
    while i>0 and j>0:
        path.append((i-1,j-1))
        step=np.argmin([D[i-1,j-1],D[i-1,j],D[i,j-1]])
        if step==0: i-=1; j-=1
        elif step==1: i-=1
        else: j-=1
    path=np.array(path[::-1])
    return cost,D[1:,1:],path

def interpolate(a,n=64):
    old=np.linspace(0,1,len(a)); new=np.linspace(0,1,n)
    return np.stack([np.interp(new,old,a[:,k]) for k in range(a.shape[1])],axis=1).ravel()

def save_sequences(path, sequences, **extras):
    lengths=np.array([len(a) for a in sequences],dtype=np.int32)
    np.savez_compressed(path,frames=np.concatenate(sequences),lengths=lengths,**extras)

def read_sequences(path):
    with np.load(path,allow_pickle=False) as z:
        frames=z['frames']; ends=np.r_[0,np.cumsum(z['lengths'])]
        seq=[frames[ends[i]:ends[i+1]] for i in range(len(ends)-1)]
        extra={k:z[k] for k in z.files if k not in ['frames','lengths']}
    return seq,extra

def load_model(root):
    seq,z=read_sequences(Path(root)/'results'/'reference_model.npz')
    return seq,z

def predict_audio(source, root):
    refs,z=load_model(root)
    y,meta=preprocess(source); f=mfcc(y)
    f=(f-z['mean'])/z['scale']
    distances=np.array([dtw_score(f,r) for r in refs])
    best=int(np.argmin(distances))
    return int(z['labels'][best]),distances,best,y,f,meta
