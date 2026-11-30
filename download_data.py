"""Reproducible, resumable subset of the original AudioMNIST corpus."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, json, time, urllib.request, uuid
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
COMMIT = '630d7dab4c040882834de6fa21baf9a60372accd'
BASE = f'https://raw.githubusercontent.com/soerenab/AudioMNIST/{COMMIT}'
SEED = 42

def make_manifest():
    rng = np.random.default_rng(SEED)
    rows = []
    for s in range(1, 61):
        for d in range(10):
            for r in sorted(rng.choice(50, 5, replace=False)):
                name = f'{d}_{s:02d}_{r}.wav'
                rows.append(dict(file=name, digit=d, speaker=f'{s:02d}', repetition=int(r),
                                 relative_path=f'data/{s:02d}/{name}'))
    return pd.DataFrame(rows)

def fetch_one(row):
    path = ROOT / row['relative_path']
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            if path.exists():
                content = path.read_bytes()
            else:
                req = urllib.request.Request(f"{BASE}/{row['relative_path']}", headers={'User-Agent':'AudioAtlas-academic/1.0'})
                content = urllib.request.urlopen(req, timeout=40).read()
            if content[:4] != b'RIFF' or content[8:12] != b'WAVE':
                raise ValueError('Invalid WAV header')
            if not path.exists():
                tmp = path.with_suffix('.'+uuid.uuid4().hex+'.part'); tmp.write_bytes(content); tmp.replace(path)
            return hashlib.sha256(content).hexdigest()
        except Exception:
            if attempt == 3: raise
            time.sleep(0.5 * (attempt + 1))

def download(workers=12):
    df = make_manifest()
    sha = {}
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_one, row): i for i,row in df.iterrows()}
        for n, f in enumerate(as_completed(futures),1):
            try: sha[futures[f]] = f.result()
            except Exception as e: failures.append((df.iloc[futures[f]]['file'], str(e)))
            if n % 250 == 0: print(f'Download/verify {n}/{len(df)}', flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} downloads failed; rerun to resume. {failures[:3]}')
    df['sha256'] = [sha[i] for i in df.index]
    df.to_csv(ROOT/'results'/'download_manifest.csv', index=False)
    for name in ['LICENSE','README.md']:
        p = ROOT/'results'/f'source_{name}'
        if not p.exists(): p.write_bytes(urllib.request.urlopen(f'{BASE}/{name}', timeout=40).read())
    print('Verified 3,000 real AudioMNIST WAV files.', flush=True)
    return df

if __name__ == '__main__':
    (ROOT/'results').mkdir(exist_ok=True)
    download()
