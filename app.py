from pathlib import Path
import io, json, urllib.request
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import librosa
from analysis_core import preprocess, mfcc, dtw_alignment, dtw_score, load_model, predict_audio, SR
from download_data import BASE

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
st.set_page_config(page_title='AudioAtlas · Hear the pattern',page_icon='◉',layout='wide')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root{--navy:#1e274b;--yellow:#ffeb86;--red:#cd4d65;--paper:#fff9e9}
.stApp{background:#1e274b;background-image:radial-gradient(#ffffff08 1px,transparent 1px);background-size:8px 8px;color:#fff9e9}
html,body,[class*="css"],.stMarkdown,p{font-family:'DM Sans',sans-serif}
.block-container{max-width:1360px;padding:1.6rem 3rem 3rem}
header[data-testid="stHeader"]{background:transparent}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.04em;color:#fff9e9!important}
.masthead{display:flex;justify-content:space-between;align-items:center;border-radius:40px;padding:17px 26px;background:#fff9e9;color:#1e274b;margin-bottom:38px;font-size:12px;letter-spacing:.08em}
.brand{font-size:22px;font-weight:800;letter-spacing:-1px}.brand span{color:#bb354e}
.masthead .stamp{background:#1e274b;color:#ffeb86;border-radius:20px;padding:7px 14px;font-size:10px}
.hero{display:grid;grid-template-columns:1.3fr 1fr;gap:34px;align-items:center;margin:12px 0 28px}
.eyebrow{font-size:11px;text-transform:uppercase;letter-spacing:.19em;color:#ffeb86;margin-bottom:17px}
.hero-title{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:clamp(48px,5.4vw,82px);line-height:1.02;letter-spacing:-.065em;color:#cd4d65;-webkit-text-stroke:1px #fff9e9;text-shadow:2px 3px 0 #642c45}
.hero-title em{font-family:Georgia,serif;font-weight:400;color:#ffeb86;-webkit-text-stroke:0;text-shadow:none;letter-spacing:-.055em}
.hero p{font-size:14px;line-height:1.8;max-width:480px;color:#d5d9ee;margin-top:23px}
.ticket{position:relative;transform:rotate(-4deg);background:#ffeb86;color:#1e274b;padding:27px 30px 21px;box-shadow:14px 14px 0 #cd4d65;border:1px solid #c1a552;max-width:410px;margin:12px auto 28px}
.ticket:before,.ticket:after{content:'';position:absolute;width:26px;height:26px;background:#1e274b;border-radius:50%;top:60%}.ticket:before{left:-14px}.ticket:after{right:-14px}
.ticket-top{font-size:10px;text-transform:uppercase;letter-spacing:.15em;border-bottom:1px solid #1e274b55;padding-bottom:15px}
.ticket-big{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:55px;letter-spacing:-.05em;line-height:1.15;margin-top:8px}
.ticket-bottom{display:flex;justify-content:space-between;border-top:1px dashed #1e274b88;padding-top:15px;font-size:10px;letter-spacing:.07em}
.section-tag{color:#ffeb86;font-size:11px;letter-spacing:.17em;text-transform:uppercase;margin-top:22px;margin-bottom:6px}
.note{border-left:3px solid #ffeb86;padding:10px 17px;color:#d5d9ee;font-size:13px;line-height:1.8;background:#ffffff06;border-radius:0 8px 8px 0;margin:14px 0 22px}
[data-testid="stMetric"]{border-top:1px solid #929bbf77;border-bottom:1px solid #929bbf33;padding:18px 0;background:transparent}
[data-testid="stMetricLabel"]{color:#bfc7e1;font-size:12px}
[data-testid="stMetricValue"]{color:#ffeb86;font-family:'Space Grotesk',sans-serif;font-size:36px}
.stTabs [data-baseweb="tab-list"]{gap:26px;border-bottom:1px solid #8a94b34d}
.stTabs [data-baseweb="tab"]{font-size:13px;color:#c6cde3;padding:12px 0 18px;background:transparent}
.stTabs [aria-selected="true"]{color:#ffeb86!important}.stTabs [data-baseweb="tab-highlight"]{background:#cd4d65}
.stButton>button,.stDownloadButton>button{border-radius:28px;border:1px solid #e08ba0;background:#b93652;color:#fff9e9;padding:9px 23px;font-weight:600}
div[data-testid="stDataFrame"]{border:1px solid #929bbf55;border-radius:10px}
.footer{border-top:1px solid #929bbf55;margin-top:45px;padding-top:20px;display:flex;justify-content:space-between;font-size:10px;letter-spacing:.13em;color:#adb7d8}
@media(max-width:750px){.block-container{padding:1rem}.hero{grid-template-columns:1fr}.hero-title{font-size:52px}.masthead .meta{display:none}.ticket{max-width:320px}.stTabs [data-baseweb="tab-list"]{gap:18px}}
</style>''',unsafe_allow_html=True)

@st.cache_data
def load_results():
    s=json.loads((OUT/'summary.json').read_text())
    m=pd.read_csv(OUT/'metadata.csv',dtype={'speaker':str})
    p=pd.read_csv(OUT/'test_predictions.csv',dtype={'speaker':str})
    return s,m,p

@st.cache_data(show_spinner=False)
def audio_bytes(relative_path):
    p=ROOT/relative_path
    if p.exists(): return p.read_bytes()
    request=urllib.request.Request(f'{BASE}/{relative_path}',headers={'User-Agent':'AudioAtlas-academic/1.0'})
    return urllib.request.urlopen(request,timeout=25).read()

def get_audio(relative_path):
    try: return audio_bytes(relative_path)
    except Exception:
        st.warning('Rekaman ini belum tersedia offline. Sambungkan internet atau jalankan download_data.py.')
        return None

def style(fig,height=350):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='DM Sans, sans-serif',color='#e4e8f4',size=12),height=height,
        margin=dict(l=20,r=20,t=30,b=35),colorway=['#ffeb86','#dc6b87','#92addc','#a1c7ba'],
        legend=dict(orientation='h',y=1.1,x=0),hoverlabel=dict(bgcolor='#fff9e9',font_color='#1e274b'))
    fig.update_xaxes(gridcolor='#ffffff0d',zeroline=False)
    fig.update_yaxes(gridcolor='#ffffff0d',zeroline=False)
    return fig

def chart(fig,key=None,height=350): st.plotly_chart(style(fig,height),width='stretch',key=key)
def tag(t): st.markdown(f'<div class="section-tag">{t}</div>',unsafe_allow_html=True)
def note(t): st.markdown(f'<div class="note">{t}</div>',unsafe_allow_html=True)

if not (OUT/'summary.json').exists():
    st.error('Hasil analisis belum ditemukan. Ekstrak seluruh ZIP, atau jalankan python run_analysis.py terlebih dahulu.')
    st.stop()
S,M,P=load_results()
st.markdown('''<div class="masthead"><div class="brand">audio<span>atlas.</span></div><div class="meta">AN EXPLORATION OF THE SPOKEN DIGIT</div><div class="stamp">ADS / KELOMPOK 05</div></div>''',unsafe_allow_html=True)
bars=''.join(f'<rect x="{i*10}" y="{40-(8+(i*17)%32)}" width="5" height="{2*(8+(i*17)%32)}" rx="2" fill="#b93652"/>' for i in range(30))
st.markdown(f'''<div class="hero"><div><div class="eyebrow">SOUND → PATTERN → UNDERSTANDING</div><div class="hero-title">Hear the<br><em>pattern.</em></div><p>Bagaimana komputer mengenali angka dari suara?<br>Jelajahi rekaman, lihat pola ucapan, dan temukan apa yang terjadi ketika suara bertemu statistik.</p></div><div class="ticket"><div class="ticket-top">FIELD NOTES / AUDIO MNIST / ENGLISH DIGITS</div><div class="ticket-big">Ten digits.<br>Many voices.</div><svg viewBox="0 0 300 80" style="width:100%;margin:16px 0">{bars}</svg><div class="ticket-bottom"><span>60 VOICES · 3,000 RECORDINGS</span><span>VOL. 01 ↗</span></div></div></div>''',unsafe_allow_html=True)

cols=st.columns(4)
for c,label,value in zip(cols,['Rekaman dianalisis','Speaker pada data uji','Akurasi DTW / test','Macro-F1 / test'],
    [f"{S['n_recordings']:,}",12,f"{S['dtw']['accuracy']:.1%}",f"{S['dtw']['macro_f1']:.3f}"]): c.metric(label,value)
note('Hasil dari subset 3.000 rekaman AudioMNIST. Data uji berisi 600 rekaman dari 12 speaker yang tidak muncul pada data latih maupun validasi.')
tabs=st.tabs(['01 / Overview','02 / Listening room','03 / Inside DTW','04 / Model report','05 / Tempo lab','06 / Study notes'])

with tabs[0]:
    tag('THE COLLECTION');st.subheader('Satu angka, banyak cara mengucapkannya.')
    c1,c2=st.columns([1.25,1])
    with c1:
        chart(px.box(M,x='digit',y='duration_trimmed',color_discrete_sequence=['#ffeb86'],
            labels={'digit':'Angka','duration_trimmed':'Durasi setelah trim (detik)'},points=False),key='duration')
    with c2:
        tag('RESEARCH QUESTION')
        st.markdown('Seberapa baik **MFCC + DTW + 1-NN** mengenali angka ketika orang yang berbicara belum pernah muncul pada data latih?')
        st.markdown('DTW membandingkan urutan pola suara sambil menyesuaikan perbedaan waktunya. Pembanding memakai MFCC yang diinterpolasi ke 64 frame, lalu jarak Euclidean.')
        st.markdown(f"**{S['n_references']} rekaman referensi** dipilih melalui evaluasi pada data validasi. Pemilihan ini selesai sebelum data uji dievaluasi.")
    tag('FEATURE SPACE');st.subheader('Peta ringkas karakter suara')
    emb=pd.read_csv(OUT/'pca.csv',dtype={'speaker':str});emb['digit']=emb.digit.astype(str)
    subset=st.radio('Tampilkan partisi',options=['train','validation','test'],index=2,horizontal=True,key='pca_split')
    if subset:
        chart(px.scatter(emb[emb.split==subset],x='PC1',y='PC2',color='digit',hover_data=['file','speaker'],
            color_discrete_sequence=['#ffeb86','#e87995','#91b8ef','#aed8bf','#c2acf4','#d7aa78','#64bbb5','#efb6bd','#d9deeb','#b0b765'],
            labels={'digit':'Angka'}),key='pca',height=420)
    st.caption(f"PCA dari mean dan simpangan baku 13 MFCC; scaler dan PCA hanya dilatih pada train. Dua komponen menjelaskan {sum(S['pca_variance']):.1%} variasi. Tumpang tindih pada proyeksi 2D tidak otomatis berarti model gagal.")

with tabs[1]:
    tag('LISTEN CLOSELY');st.subheader('Dengarkan suara. Lihat jejaknya.')
    a,b,c=st.columns([1,1,2])
    d=a.selectbox('Angka',list(range(10)),key='listen_digit')
    sp=b.selectbox('Speaker',sorted(M.speaker.unique()),key='listen_speaker')
    selection=M[(M.digit==d)&(M.speaker==sp)]
    name=c.selectbox('Rekaman',selection.file.tolist(),key='listen_file')
    row=selection[selection.file==name].iloc[0]
    content=get_audio(row.relative_path)
    if content:
        st.audio(content,format='audio/wav')
        y,meta=preprocess(io.BytesIO(content));f=mfcc(y)
        aa,bb,cc=st.columns(3)
        aa.metric('Durasi asli',f"{meta['duration_original']:.3f} s")
        bb.metric('Durasi setelah trim',f"{meta['duration_trimmed']:.3f} s")
        cc.metric('Partisi',row.split)
        mode=st.radio('Representasi suara',['Waveform','Log-Mel spectrogram','MFCC'],horizontal=True)
        if mode=='Waveform':
            chart(go.Figure(go.Scatter(x=np.arange(len(y))[::8]/SR,y=y[::8],line_color='#ffeb86')).update_layout(xaxis_title='Waktu (detik)',yaxis_title='Amplitudo ternormalisasi'),key='wave')
        elif mode=='Log-Mel spectrogram':
            spec=librosa.power_to_db(librosa.feature.melspectrogram(y=y,sr=SR,n_fft=400,hop_length=160,n_mels=40,center=False),ref=np.max)
            chart(go.Figure(go.Heatmap(z=spec,x=np.arange(spec.shape[1])*.01,y=np.arange(40),colorscale='Magma',colorbar_title='dB')).update_layout(xaxis_title='Waktu (detik)',yaxis_title='Mel band'),key='spec')
        else:
            chart(go.Figure(go.Heatmap(z=f.T,x=np.arange(len(f))*.01,y=np.arange(1,14),colorscale='RdYlBu')).update_layout(xaxis_title='Waktu (detik)',yaxis_title='Koefisien MFCC'),key='mfcc')
    tag('TRY YOUR OWN');st.subheader('Apa angka dalam rekaman ini?')
    note('Gunakan satu angka 0–9 dalam bahasa Inggris, WAV mono/stereo, maksimal 10 detik. Model akan selalu memilih satu angka; hasilnya belum dapat dipakai untuk menolak suara di luar kelas atau sebagai probabilitas kepastian.')
    upload=st.file_uploader('Unggah WAV',type=['wav'],key='upload')
    use_selected=st.checkbox('Gunakan rekaman yang dipilih di atas',value=True)
    if st.button('Kenali angka ↗',key='predict'):
        source=upload.getvalue() if upload else (content if use_selected else None)
        if source is None: st.info('Pilih rekaman atau unggah WAV terlebih dahulu.')
        else:
            try:
                with st.spinner('Membandingkan pola suara…'):
                    pred,dist,best,yy,ff,mm=predict_audio(io.BytesIO(source),ROOT)
                    _,z=load_model(ROOT)
                st.metric('Prediksi angka',str(pred))
                if not upload and row.split=='train': st.caption('Contoh ini berasal dari train; gunakan test untuk demonstrasi penutur baru.')
                rank=pd.DataFrame({'Angka':range(10),'Jarak DTW minimum':[float(dist[z['labels']==k].min()) for k in range(10)]}).sort_values('Jarak DTW minimum')
                chart(px.bar(rank,x='Angka',y='Jarak DTW minimum',color_discrete_sequence=['#ffeb86']),key='ranking')
                st.caption(f"Referensi terdekat: {z['files'][best]}. Jarak yang lebih kecil berarti pola lebih dekat, bukan probabilitas.")
            except Exception as e: st.error(f'Audio belum bisa diproses: {e}')

with tabs[2]:
    tag('THE ALIGNMENT');st.subheader('Dua ucapan, satu jalur penyelarasan.')
    x1,x2=st.columns(2)
    name1=x1.selectbox('Rekaman A',M.file.tolist(),index=0,key='align_a')
    candidates=M[(M.digit==int(M[M.file==name1].iloc[0].digit)) & (M.speaker!=M[M.file==name1].iloc[0].speaker)]
    name2=x2.selectbox('Rekaman B',M.file.tolist(),index=int(candidates.index[0]),key='align_b')
    if st.button('Lihat alignment ↗',key='align'):
        ra=M[M.file==name1].iloc[0];rb=M[M.file==name2].iloc[0]
        ba=get_audio(ra.relative_path);bb=get_audio(rb.relative_path)
        if ba and bb:
            with st.spinner('Menyelaraskan dua urutan MFCC…'):
                ya,_=preprocess(io.BytesIO(ba));yb,_=preprocess(io.BytesIO(bb));_,z=load_model(ROOT)
                fa=(mfcc(ya)-z['mean'])/z['scale'];fb=(mfcc(yb)-z['mean'])/z['scale']
                local,cumulative,path=dtw_alignment(fa,fb)
            l,r=st.columns(2)
            l.audio(ba);r.audio(bb)
            fig=go.Figure(go.Heatmap(z=local,colorscale='Magma',colorbar_title='Biaya lokal'))
            fig.add_trace(go.Scatter(x=path[:,1],y=path[:,0],mode='lines',line=dict(color='#ffeb86',width=2),name='Warping path'))
            fig.update_layout(xaxis_title='Frame B',yaxis_title='Frame A')
            chart(fig,key='alignment',height=440)
            st.metric('Biaya kumulatif ÷ panjang jalur',f'{dtw_score(fa,fb):.3f}')
            note('Jalur yang membelok menunjukkan bagian ucapan yang diselaraskan pada waktu berbeda. Skor dihitung dengan mencari jalur berbiaya kumulatif minimum, lalu membaginya dengan panjang jalur tersebut.')
    pair=pd.read_csv(OUT/'pair_distances.csv');pair['Pasangan']=pair.same_digit.map({True:'Angka sama',False:'Angka berbeda'})
    chart(px.box(pair,x='Pasangan',y='dtw_distance',color='Pasangan',color_discrete_sequence=['#ffeb86','#dc6b87'],points=False,labels={'dtw_distance':'Jarak DTW'}),key='pairs')
    st.caption('600 pasangan eksploratif dari train, selalu lintas speaker. Pasangan dapat berbagi rekaman; boxplot ini bersifat deskriptif.')

with tabs[3]:
    tag('ON UNSEEN SPEAKERS');st.subheader('Bagaimana hasilnya pada suara baru?')
    compare=pd.DataFrame([dict(Metode='MFCC + DTW',**S['dtw']),dict(Metode='MFCC + Euclidean',**S['euclidean'])])
    c1,c2=st.columns([1,1])
    with c1:
        chart(px.bar(compare.melt(id_vars='Metode',var_name='Metrik',value_name='Skor'),x='Metrik',y='Skor',color='Metode',barmode='group',range_y=[0,1],color_discrete_sequence=['#ffeb86','#dc6b87']),key='comparison')
    with c2:
        st.markdown(f"Akurasi DTW: **{S['dtw']['accuracy']:.2%}**; interval bootstrap klaster speaker 95%: **{S['dtw_accuracy_ci'][0]:.2%}–{S['dtw_accuracy_ci'][1]:.2%}**.")
        lo,hi=S['difference_ci']
        st.markdown(f"Selisih akurasi DTW − Euclidean: **{S['accuracy_difference']*100:+.2f} poin persentase**, interval 95% **[{lo*100:+.2f}, {hi*100:+.2f}]**.")
        st.markdown('Interval memperhitungkan pengelompokan 50 rekaman per speaker melalui 2.000 resampling speaker. Hanya 12 speaker uji; ketidakpastian generalisasi masih perlu diperhatikan.')
    model=st.selectbox('Confusion matrix',['DTW','Euclidean'],key='cm_model')
    cm=pd.read_csv(OUT/f"confusion_{model.lower()}.csv",index_col=0)
    chart(px.imshow(cm.to_numpy(),x=[str(i) for i in range(10)],y=[str(i) for i in range(10)],text_auto=True,color_continuous_scale=['#20294d','#914365','#ffeb86'],labels=dict(x='Prediksi',y='Aktual',color='Jumlah')),key='cm',height=480)
    report=pd.read_csv(OUT/f"report_{model.lower()}.csv",index_col=0)
    st.dataframe(report.iloc[:10].round(3),width='stretch')
    tag('ERROR LISTENING');st.subheader('Apa yang masih tertukar?')
    filt=st.radio('Tampilkan',['Salah diprediksi','Semua data uji'],horizontal=True,key='errors_filter')
    errs=P[P.digit!=P.pred_dtw] if filt=='Salah diprediksi' else P
    if len(errs):
        errname=st.selectbox('Pilih hasil prediksi',errs.file.tolist(),key='error_clip')
        rr=errs[errs.file==errname].iloc[0];st.write(f"Aktual **{rr.digit}** → prediksi **{rr.pred_dtw}** · speaker {rr.speaker}")
        bts=get_audio(rr.relative_path)
        if bts:st.audio(bts)
        st.caption(f'Referensi terdekat: {rr.nearest_reference}. Dengarkan sebelum mengaitkan kesalahan dengan artikulasi atau karakter speaker.')
    else:st.info('Tidak ada kesalahan pada pilihan ini.')
    st.download_button('Unduh prediksi data uji ↓',P.to_csv(index=False).encode(),'test_predictions.csv','text/csv')

with tabs[4]:
    tag('A CONTROLLED EXPERIMENT');st.subheader('Kalau tempo berubah, apakah angka tetap terbaca?')
    tempo=pd.read_csv(OUT/'tempo_predictions.csv');ts=tempo.groupby('rate').correct.agg(['mean','count']).reset_index()
    ts['Kondisi']=ts.rate.map({.8:'0,8× / lebih lambat',1.:'1,0× / asli',1.2:'1,2× / lebih cepat'})
    chart(px.bar(ts,x='Kondisi',y='mean',text=ts['mean'].map(lambda v:f'{v:.1%}'),range_y=[0,1.05],color_discrete_sequence=['#ffeb86'],labels={'mean':'Akurasi'}),key='tempo')
    note('Eksperimen tambahan pada 60 rekaman uji yang sama di ketiga kondisi: 10 angka × 6 speaker. Time-stretch mempertahankan pitch. Hasil ini bersifat eksploratif dan tidak mewakili seluruh 600 rekaman uji.')
    tname=st.selectbox('Dengarkan contoh perubahan tempo',tempo.file.unique().tolist(),key='tempo_clip')
    rr=M[M.file==tname].iloc[0];bt=get_audio(rr.relative_path)
    if bt:
        yy,_=preprocess(io.BytesIO(bt))
        for column,rate in zip(st.columns(3),[.8,1.,1.2]):
            column.markdown(f'**{rate:.1f}×**')
            audio=yy if rate==1 else librosa.effects.time_stretch(y=yy,rate=rate,n_fft=400,hop_length=160)
            column.audio(audio,sample_rate=SR)
            r=tempo[(tempo.file==tname)&(tempo.rate==rate)].iloc[0]
            column.caption(f'Aktual {r.digit} · prediksi {r.pred}')

with tabs[5]:
    tag('HOW THE STUDY WORKS');st.subheader('Catatan analisis, sumber, dan batas interpretasi.')
    st.markdown('''1. **Sampel seimbang:** 5 pengulangan acak per angka per speaker, seed 42; 3.000 dari 30.000 rekaman asli.
2. **Pemisahan speaker:** 36 train, 12 validation, 12 test; 1.800 / 600 / 600 rekaman.
3. **Preprocessing:** mono, resample 16 kHz, trim hening 30 dB, normalisasi puncak amplitudo.
4. **Fitur:** 13 MFCC, 40 Mel bands, frame 25 ms dan hop 10 ms. Mean dan SD koefisien dihitung dari frame train saja.
5. **Model:** exact DTW, biaya lokal Euclidean; 1-NN dengan 180 atau 360 referensi. Jumlah dipilih berdasarkan macro-F1 validation.
6. **Pembanding:** interpolasi MFCC menjadi 64 frame + 1-NN Euclidean; referensi dan data uji sama.
7. **Evaluasi:** accuracy, macro-F1, metrik per angka, confusion matrix, bootstrap klaster penutur, dan tempo terkontrol.''')
    st.dataframe(M.groupby('split').agg(Rekaman=('file','count'),Penutur=('speaker','nunique')).reindex(['train','validation','test']),width='stretch')
    st.markdown('**Batas interpretasi.** Hanya angka bahasa Inggris yang diucapkan secara terpisah. Tidak mengukur transkripsi kalimat, angka bahasa Indonesia, atau performa pada semua mikrofon dan kondisi bising. Jarak model tidak menunjukkan confidence terkalibrasi.')
    st.markdown(f"**Provenance.** WAV asli dari [AudioMNIST](https://github.com/soerenab/AudioMNIST), commit `{S['source_commit']}`. Dataset yang ditautkan pada tugas: [Kaggle Audio MNIST](https://www.kaggle.com/datasets/sripaadsrinivasan/audio-mnist). Berkas unduhan dilengkapi manifest SHA-256. Lisensi sumber disertakan.")
    if (OUT/'executive_summary.md').exists():
        with st.expander('Baca executive summary lengkap'):
            st.markdown((OUT/'executive_summary.md').read_text())
    st.download_button('Unduh metadata analisis ↓',M.to_csv(index=False).encode(),'metadata.csv','text/csv')
    st.download_button('Unduh ringkasan hasil ↓',json.dumps(S,indent=2),'summary.json','application/json')

st.markdown('<div class="footer"><span>AUDIOATLAS / STATISTICAL DATA ANALYSIS</span><span>LISTEN. ALIGN. UNDERSTAND.</span></div>',unsafe_allow_html=True)
