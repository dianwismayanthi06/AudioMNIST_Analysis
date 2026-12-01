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
st.set_page_config(page_title='AudioAtlas · Hear the pattern',page_icon='🎧',layout='wide')
st.html(r'''<style>
:root{--pink:#d83f87;--plum:#2a1b3d;--violet:#44318d;--coral:#e98074;--sage:#a4b3b6;--cream:#fbf3f6;--lavender:#b6a0d2;--ink:#170e24;--mx:0;--my:0;color-scheme:dark}
*{box-sizing:border-box}html{overflow-x:clip;scroll-behavior:smooth;scroll-padding-top:110px}body{margin:0;background:var(--plum);color:var(--cream);font:400 16px/1.6 'DM Sans',sans-serif;overflow-x:hidden}button,a,input{-webkit-tap-highlight-color:transparent}button,input{font:inherit}button,a{touch-action:manipulation}button{cursor:pointer}a{color:inherit;text-decoration:none}button:focus-visible,a:focus-visible,input:focus-visible{outline:3px solid var(--coral);outline-offset:5px}button:disabled{opacity:.6;cursor:wait}::selection{background:var(--pink);color:white}svg{display:block}button{color:inherit}.skip{position:fixed;left:18px;top:-100px;z-index:100;background:var(--cream);color:var(--plum);padding:12px 20px;border-radius:22px}.skip:focus{top:12px}
.grain{position:fixed;inset:0;pointer-events:none;z-index:20;opacity:.034;background-image:url("data:image/svg+xml,%3Csvg viewBox='0 0 150 150' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noise'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.82' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' opacity='.8' filter='url(%23noise)'/%3E%3C/svg%3E")}
.site-header{position:absolute;z-index:30;left:0;right:0;top:24px;padding:0 4.5%}.nav{max-width:1440px;margin:auto;min-height:76px;border-radius:50px;padding:13px 17px 13px 28px;background:var(--cream);color:var(--plum);display:flex;align-items:center;justify-content:space-between;gap:24px;box-shadow:0 10px 40px #12071d14}.brand{display:flex;align-items:center;gap:10px;font-family:'Space Grotesk',sans-serif;font-size:26px;font-weight:700;letter-spacing:-1.4px;line-height:1}.brand em{font-style:normal;color:var(--pink)}.brand-mark{height:26px;display:flex;gap:4px;align-items:center}.brand-mark i{display:block;width:5px;background:var(--pink);border-radius:5px;height:16px}.brand-mark i:nth-child(2){height:27px}.brand-mark i:nth-child(3){height:21px}.nav-links{display:flex;align-items:center;gap:34px;font-weight:600;font-size:14px}.nav-links a{position:relative;padding:8px 0}.nav-links a:after{content:'';position:absolute;left:0;right:100%;height:2px;bottom:3px;background:var(--pink);transition:right .25s}.nav-links a:hover:after{right:0}.motion-toggle{display:flex;align-items:center;justify-content:center;gap:9px;min-width:135px;background:var(--violet);border:0;border-radius:30px;padding:12px 18px;font-size:14px;font-weight:600;color:var(--cream)}.mini-eq{display:flex;gap:3px;height:16px;align-items:center}.mini-eq i{height:12px;width:3px;background:var(--cream);border-radius:2px;animation:eq .8s alternate infinite}.mini-eq i:nth-child(2){animation-delay:-.3s;height:6px}.mini-eq i:nth-child(3){animation-delay:-.5s}.mobile-menu{display:none;background:none;border:0;padding:8px;color:var(--plum)}
.hero{position:relative;min-height:890px;isolation:isolate;padding:160px 5.5% 72px;background:radial-gradient(ellipse at 80% 36%,#5b3ca6 0,transparent 45%),radial-gradient(ellipse at 12% 67%,#59325366 0,transparent 50%),linear-gradient(145deg,#21152f 10%,#2a1b3d 48%,#36245c);overflow:hidden}.hero:before{content:'';position:absolute;inset:0;z-index:-1;background:radial-gradient(circle,#ffffff13 1px,transparent 1.5px);background-size:8px 8px;mask-image:linear-gradient(110deg,transparent 12%,black 75%);opacity:.45}.hero-inner{position:relative;max-width:1340px;margin:auto;display:grid;grid-template-columns:1fr 1.08fr;align-items:center;gap:16px;min-height:600px}.hero-copy{position:relative;z-index:4;padding-bottom:40px}.kicker{display:inline-flex;align-items:center;gap:14px;letter-spacing:.19em;font-size:13px;font-weight:600;text-transform:uppercase;color:var(--sage)}.kicker:before{content:'';width:28px;height:1px;background:currentColor}.hero h1{font-family:'Space Grotesk',sans-serif;font-size:clamp(82px,8vw,126px);font-weight:700;line-height:.94;letter-spacing:-.08em;margin:30px 0 32px}.hero h1 .top-line{display:block;white-space:nowrap}.hero h1 .serif{position:relative;display:block;color:var(--pink);font-family:Georgia,'Times New Roman',serif;font-style:italic;font-size:1.2em;letter-spacing:-.075em;font-weight:400;line-height:1.08;-webkit-text-stroke:1px var(--cream);text-shadow:4px 6px 0 #160d24}.underline{position:absolute;left:0;bottom:-17px;width:88%;height:25px;overflow:visible}.underline path{stroke:var(--coral);stroke-width:3;fill:none;stroke-linecap:round;stroke-dasharray:650;stroke-dashoffset:650;animation:draw 1.5s .7s forwards}.hero-description{max-width:380px;color:#e4d8ef;font-size:16px;line-height:1.8;margin:40px 0 30px}.hero-actions{display:flex;align-items:center;gap:22px;flex-wrap:wrap}.button{display:inline-flex;align-items:center;justify-content:center;gap:12px;min-height:54px;padding:13px 28px;border-radius:35px;border:1px solid #ffffff55;font-size:15px;font-weight:600;transition:transform .25s,box-shadow .25s,background .25s}.button:hover{transform:translateY(-3px);box-shadow:0 9px 22px #0d041633}.button-pink{background:linear-gradient(140deg,#e65c98,#c22d72);border:1px solid #f5c4da;box-shadow:inset 0 2px 3px #ffffff4d,0 5px 0 #1a0e28}.play-link{display:flex;align-items:center;gap:10px;font-size:14px}.play-link .round{border:1px solid #a18cb0;border-radius:50%;width:39px;height:39px;display:grid;place-items:center;transition:background .25s}.play-link:hover .round{background:var(--pink)}.hero-caption{position:absolute;bottom:18px;left:0;font-size:12px;letter-spacing:.13em;text-transform:uppercase;color:#bfaccf}
.hero-art{position:relative;height:600px;perspective:1100px;transform:translate(calc(var(--mx)*-7px),calc(var(--my)*-6px));transition:transform .5s ease-out;isolation:isolate}.art-orbit{position:absolute;width:610px;height:610px;top:-28px;left:-23px;border:1px solid #b8a4de29;border-radius:50%;transform:rotate(-18deg) scaleY(.83);z-index:-3}.art-orbit:after{content:'';position:absolute;inset:47px;border:1px solid #b8a4de21;border-radius:50%}.art-orbit:before{content:'';position:absolute;inset:-48px;border:1px dashed #b8a4de20;border-radius:50%}.back-card{position:absolute;left:140px;top:132px;width:350px;height:355px;transform:rotate(12deg);background:var(--pink);border:1px solid #f5a8cc;box-shadow:0 28px 50px #10071a4d;z-index:-1}.back-card:after{content:'';position:absolute;inset:17px;border:1px solid #f2a2c455}.vinyl-wrap{position:absolute;top:9px;left:30px;width:345px;height:345px;animation:bob 7s ease-in-out infinite}.vinyl{position:absolute;inset:0;border-radius:50%;background:repeating-radial-gradient(circle at 50%,transparent 0px,transparent 3px,#94859a24 4px,transparent 5px),conic-gradient(from 20deg,#100f15,#403944 18%,#111016 25%,#08080d 43%,#57505d 50%,#15131b 58%,#050509 70%,#342d3b 83%,#100f15);border:2px solid #7e738557;box-shadow:0 18px 45px #12071b90,inset 0 0 0 10px #1b17222e;animation:spin 18s linear infinite}.vinyl-label{position:absolute;width:110px;height:110px;top:50%;left:50%;transform:translate(-50%,-50%);border-radius:50%;background:radial-gradient(circle,var(--ink) 0 5px,var(--coral) 6px 10px,var(--pink) 11px 100%);display:grid;place-items:center;border:1px solid #f4a2c17d}.vinyl-label span{position:absolute;top:20px;font-size:10px;letter-spacing:.15em;font-weight:700;color:var(--cream)}.vinyl-label small{position:absolute;bottom:22px;font-size:8px;letter-spacing:.1em}.vinyl-wrap:after{content:'';position:absolute;inset:9px;border:1px solid #ded5e12b;border-radius:50%;pointer-events:none}.cassette-wrap{position:absolute;left:16px;top:246px;width:437px;height:271px;transform:rotate(-10deg);animation:tapeFloat 8s ease-in-out infinite;filter:drop-shadow(10px 25px 15px #11091e60);z-index:3}.cassette{height:100%;position:relative;border-radius:20px;border:2px solid #e2cbdc;background:linear-gradient(155deg,#faf0eb 5%,#c7adbc 70%,#988399);box-shadow:inset 2px 3px 1px #fffdf8,inset -4px -6px 0 #58425966,4px 7px 0 #624d70;padding:19px}.cassette-screw{position:absolute;width:10px;height:10px;border-radius:50%;background:linear-gradient(130deg,#baa6b2,#f1e3e8,#8d7c8c);box-shadow:0 0 0 2px #6e5b6c33}.cassette-screw:after{content:'';position:absolute;left:2px;right:2px;top:5px;height:1px;background:#6e5b6c;transform:rotate(-35deg)}.screw-a{top:12px;left:12px}.screw-b{top:12px;right:12px}.screw-c{bottom:12px;left:12px}.screw-d{bottom:12px;right:12px}.tape-label{background:#ede5ed;color:var(--plum);border:1px solid #a58b9d;border-radius:11px;height:181px;overflow:hidden}.tape-heading{height:49px;padding:6px 15px 4px;font:700 23px/1.5 'Space Grotesk',sans-serif;letter-spacing:-1px;border-bottom:7px solid var(--pink);display:flex;align-items:center;justify-content:space-between}.tape-heading span{font-size:11px;font-weight:500;letter-spacing:.1em}.tape-window{height:78px;margin:11px 31px 7px;border-radius:40px;background:linear-gradient(160deg,#24172f,#55405b);border:3px solid #b6a2b4;display:flex;align-items:center;justify-content:space-between;padding:7px 14px;position:relative;box-shadow:inset 1px 3px 8px #100817}.reel{width:53px;height:53px;border-radius:50%;background:repeating-conic-gradient(#cfc0c6 0 20deg,#302136 21deg 60deg);border:8px solid #eadfe5;box-shadow:0 0 0 2px #c5acbc;position:relative;animation:spin 7s linear infinite}.reel:after{content:'';position:absolute;inset:9px;background:#35243b;border-radius:50%;box-shadow:0 0 0 4px #af94a6}.tape-strip{width:94px;height:32px;border-top:2px solid #e1ccd455;border-bottom:2px solid #e1ccd455;display:flex;align-items:center;justify-content:center;gap:3px}.tape-strip i{width:3px;background:var(--pink);height:15px;border-radius:2px;animation:eq 1s ease-in-out alternate infinite}.tape-strip i:nth-child(3n){height:26px;animation-delay:-.2s}.tape-strip i:nth-child(2n){height:7px;animation-delay:-.6s}.tape-bottom-label{display:flex;justify-content:space-between;padding:0 17px;font-size:10px;letter-spacing:.13em}.tape-base{position:absolute;bottom:14px;left:95px;right:95px;height:43px;clip-path:polygon(11% 0,89% 0,100% 100%,0 100%);background:linear-gradient(155deg,#bfa6b8,#eee0e6);border:1px solid #92758e;display:flex;align-items:center;justify-content:space-around}.tape-base i{width:12px;height:12px;border-radius:50%;background:#36203e;box-shadow:inset 1px 2px 2px #0d0716}.tape-base i:nth-child(2),.tape-base i:nth-child(3){height:7px;width:7px}
.headphones{position:absolute;top:183px;right:-43px;width:248px;height:348px;z-index:5;filter:drop-shadow(12px 22px 14px #180b293f);transform:rotate(13deg);animation:phonesFloat 7s ease-in-out -2s infinite}.sticker{position:absolute;z-index:6;display:grid;place-items:center}.sticker-note{left:348px;top:38px;background:var(--sage);color:var(--plum);padding:13px 21px;line-height:1.05;font:italic 29px/1 Georgia,serif;transform:rotate(9deg);box-shadow:4px 5px 0 #17101f4d;border:1px solid #d0dad8}.sticker-note small{display:block;font:600 10px/1.4 'DM Sans',sans-serif;letter-spacing:.16em;margin-top:7px}.star{position:absolute;width:82px;height:82px;color:var(--coral);z-index:5;right:5px;top:80px;animation:spin 35s linear infinite}.star svg{width:100%;height:100%}.tiny-star{position:absolute;left:0;bottom:25px;color:var(--cream);width:48px;height:48px;animation:spin 28s linear infinite}.ribbon-sticker{position:absolute;right:45px;bottom:37px;background:var(--violet);color:var(--cream);border:1px solid var(--lavender);padding:12px 24px;font-size:13px;letter-spacing:.12em;text-transform:uppercase;transform:rotate(-6deg);z-index:8;box-shadow:4px 5px 0 #15091f}.art-cable{position:absolute;right:-65px;bottom:-52px;width:500px;height:265px;z-index:1;opacity:.85}.hero-bottom{max-width:1340px;margin:0 auto;display:flex;justify-content:space-between;color:var(--sage);font-size:12px;letter-spacing:.12em;text-transform:uppercase}.scroll-hint{display:flex;align-items:center;gap:12px}.scroll-line{width:60px;height:1px;background:#a4b3b65e;position:relative}.scroll-line:after{content:'';position:absolute;left:0;height:1px;width:20px;background:var(--coral);animation:slideLine 2s infinite ease-in-out}
.marquee{position:relative;z-index:8;background:var(--pink);color:var(--plum);border-top:1px solid #f38bbb;border-bottom:1px solid #f38bbb;transform:rotate(-2deg) scale(1.03);margin:-15px 0 0;padding:17px 0;overflow:hidden;box-shadow:0 12px 30px #0d04162b}.marquee-track{display:flex;gap:28px;width:max-content;animation:marquee 28s linear infinite;align-items:center}.marquee-group{display:flex;align-items:center;gap:28px;font:700 clamp(30px,3vw,44px)/1 'Space Grotesk',sans-serif;letter-spacing:-.04em;white-space:nowrap}.marquee .outline{color:transparent;-webkit-text-stroke:1px var(--cream)}.marquee b{font:400 40px/1 Georgia,serif;color:var(--cream)}
.experience{position:relative;padding:135px 6% 105px;background:var(--plum);overflow:hidden}.experience:before{content:'';position:absolute;inset:-150px -300px 0 auto;width:750px;height:700px;border:1px solid #9b82c529;border-radius:50%;transform:rotate(20deg) scaleY(.8);pointer-events:none}.experience-inner{max-width:1280px;margin:auto;display:grid;grid-template-columns:1fr 1fr;gap:85px;align-items:center}.experience-copy h2{font:600 clamp(43px,4.5vw,66px)/1.08 'Space Grotesk',sans-serif;letter-spacing:-.065em;margin:25px 0}.experience-copy h2 em{font-family:Georgia,serif;font-weight:400;color:var(--coral)}.experience-copy p{max-width:420px;color:#c5b7d0;line-height:1.85}.orbital-visual{position:relative;width:100%;aspect-ratio:1.3;max-width:510px;justify-self:center}.sound-orbit{position:absolute;left:50%;top:50%;width:300px;height:300px;border:1px solid #a58ac348;border-radius:50%;transform:translate(-50%,-50%)}.sound-orbit:nth-child(2){width:390px;height:390px;border-style:dashed}.sound-orbit:nth-child(3){width:470px;height:470px;border-color:#a58ac31c}.sound-core{position:absolute;width:185px;height:185px;left:50%;top:50%;transform:translate(-50%,-50%);background:radial-gradient(circle at 30% 25%,#e7cee8,#9274b2 50%,#4c3269);border-radius:50%;box-shadow:inset -16px -15px 30px #291b3d65,0 0 80px #9264b72e;display:grid;place-items:center}.sound-core svg{width:92px;stroke:var(--plum)}.orbit-word{position:absolute;font:600 14px/1 'Space Grotesk',sans-serif;letter-spacing:.14em;text-transform:uppercase;background:var(--plum);padding:12px;border-radius:10px}.word-a{left:12%;top:15%;color:var(--coral);transform:rotate(-15deg);animation:bob 5s ease-in-out infinite}.word-b{right:1%;top:42%;color:var(--sage);transform:rotate(13deg);animation:bob 6s ease-in-out -2s infinite}.word-c{left:20%;bottom:8%;color:#df9fbc;transform:rotate(-7deg);animation:bob 7s ease-in-out -3s infinite}.orbit-spark{position:absolute;top:15%;right:18%;width:35px;height:35px;color:var(--pink);animation:spin 15s linear infinite}
.soundcheck{position:relative;background:#22162f;padding:90px 6% 80px;scroll-margin-top:20px;overflow:hidden}.soundcheck:before{content:'';position:absolute;right:-150px;top:0;width:600px;height:600px;background:radial-gradient(ellipse,#44318d55,transparent 68%);pointer-events:none}.soundcheck-heading{max-width:1280px;margin:0 auto 45px;display:flex;align-items:end;justify-content:space-between;gap:25px}.soundcheck-heading h2{font:600 clamp(42px,4.4vw,64px)/1.05 'Space Grotesk',sans-serif;letter-spacing:-.065em;margin:20px 0 0}.soundcheck-heading h2 em{color:var(--coral);font:italic 1.12em Georgia,serif}.soundcheck-heading p{max-width:290px;color:#c5b7d0;font-size:15px;line-height:1.8;margin:0 0 3px}.player-card{position:relative;max-width:1280px;margin:auto;border-radius:25px;border:1px solid #9275a655;background:linear-gradient(120deg,#3b2852aa,#2c1b3f88);padding:34px;display:grid;grid-template-columns:230px 1fr;gap:40px;box-shadow:0 25px 55px #140a1f33}.record-player{align-self:center;display:grid;place-items:center;position:relative;height:235px}.player-record{position:absolute;width:216px;height:216px;background:repeating-radial-gradient(circle,transparent 0px,transparent 3px,#c6abcf18 4px,transparent 5px),conic-gradient(#100b17,#47334c,#100b17,#312536,#100b17);border:1px solid #80628d;border-radius:50%;animation:spin 12s linear infinite;animation-play-state:paused;box-shadow:0 12px 20px #0b05183d}.is-playing .player-record{animation-play-state:running}.player-record:before{content:'';position:absolute;inset:66px;border-radius:50%;background:var(--pink);border:1px solid #f5acd0}.player-record:after{content:'';position:absolute;inset:103px;background:var(--cream);border-radius:50%;box-shadow:0 0 0 8px #2a1b3d}.tonearm{position:absolute;width:50px;height:135px;right:-5px;top:17px;border-radius:15px;border-top:9px solid var(--sage);border-right:9px solid var(--sage);transform:rotate(13deg);transform-origin:right top;filter:drop-shadow(3px 5px 0 #1b1026);transition:transform .5s}.tonearm:after{content:'';position:absolute;right:-12px;bottom:-10px;width:17px;height:31px;background:var(--coral);border:2px solid #f1c1bd;border-radius:3px;transform:rotate(-15deg)}.is-playing .tonearm{transform:rotate(29deg)}.player-content{min-width:0}.player-top{display:flex;align-items:center;justify-content:space-between;gap:20px;margin-bottom:10px}.track-name{font-family:'Space Grotesk',sans-serif;font-size:21px;font-weight:600;letter-spacing:-.04em;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.player-caption{font-size:13px;color:#bba6c9;margin-top:3px}.source-label{font-size:11px;letter-spacing:.12em;border:1px solid #80658f;padding:5px 11px;border-radius:20px;color:#d9c9e4;white-space:nowrap}.visualizer{width:100%;height:102px;display:block;margin:12px 0 4px;border-bottom:1px solid #9275a633}.time-row{display:flex;align-items:center;gap:12px;color:#c7b8d0;font-size:12px;font-variant-numeric:tabular-nums}.seek{flex:1;height:4px;accent-color:var(--pink);cursor:pointer}.player-controls{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-top:22px}.player-main-controls{display:flex;gap:12px;align-items:center}.audio-button{width:49px;height:49px;border:1px solid #f0afd0;border-radius:50%;background:var(--pink);display:grid;place-items:center;transition:transform .2s,background .2s}.audio-button:hover{transform:scale(1.08);background:#ec5d9f}.audio-button svg{height:18px;width:18px}.choose-audio{background:transparent;border:1px solid #a089b1;border-radius:30px;padding:9px 18px;font-size:14px;color:var(--cream)}.choose-audio:hover{background:#6b4e7b55}.reset-demo{background:none;border:0;color:#cbb9d6;text-decoration:underline;text-underline-offset:4px;font-size:13px;padding:9px 5px}.volume-group{display:flex;gap:9px;align-items:center;color:#bca8c9}.volume-group input{width:78px;accent-color:var(--coral);height:4px}.volume-group svg{width:18px;height:18px}.player-status{max-width:1280px;margin:17px auto 0;color:#b8a5c5;font-size:13px;min-height:21px}.soundcheck-footnote{max-width:1280px;margin:20px auto 0;display:flex;justify-content:space-between;gap:20px;color:#a98fb8;font-size:12px}.close{position:relative;padding:110px 6% 85px;background:linear-gradient(110deg,#3e2c61,var(--violet));overflow:hidden;text-align:center}.close h2{font:600 clamp(50px,6.8vw,98px)/1 'Space Grotesk',sans-serif;letter-spacing:-.065em;margin:25px 0}.close h2 em{font-family:Georgia,serif;font-weight:400;color:var(--coral)}.close .kicker{color:#d5c4e8}.close p{color:#cdbde0}.close-star{position:absolute;left:10%;top:25%;width:60px;height:60px;color:var(--pink);animation:spin 24s linear infinite}.close-star.second{left:auto;right:9%;top:53%;width:38px;height:38px;color:var(--sage);animation-direction:reverse}.footer{padding:32px 6%;background:var(--ink);display:flex;align-items:center;justify-content:space-between;gap:22px;color:#ae9bbb}.footer-brand{font-size:21px;color:var(--cream)}.footer p{font-size:12px;letter-spacing:.07em;margin:0}.footer a:last-child{font-size:13px;text-decoration:underline;text-underline-offset:4px}.reveal{opacity:0;transform:translateY(28px);transition:opacity .8s,transform .8s}.reveal.visible{opacity:1;transform:translateY(0)}.delay-1{transition-delay:.12s}.delay-2{transition-delay:.25s}.hero .hero-copy{animation:entrance 1s .12s both}.hero-art{animation:entrance 1.1s .3s both}
@keyframes spin{to{transform:rotate(360deg)}}@keyframes eq{from{transform:scaleY(.3)}to{transform:scaleY(1)}}@keyframes bob{0%,100%{translate:0 0}50%{translate:0 -14px}}@keyframes tapeFloat{0%,100%{transform:translateY(0) rotate(-10deg)}50%{transform:translateY(-11px) rotate(-7deg)}}@keyframes phonesFloat{0%,100%{transform:translateY(0) rotate(13deg)}50%{transform:translateY(-15px) rotate(9deg)}}@keyframes draw{to{stroke-dashoffset:0}}@keyframes marquee{to{transform:translateX(-50%)}}@keyframes slideLine{0%,100%{left:0}50%{left:40px}}@keyframes entrance{from{opacity:0;translate:0 25px}to{opacity:1;translate:0 0}}
body.motion-off *,body.motion-off *:before,body.motion-off *:after{animation-play-state:paused!important;scroll-behavior:auto!important}body.motion-off .hero-art{transform:none!important}body.motion-off .reveal{opacity:1;transform:none;transition:none}body.motion-off .hero-copy,body.motion-off .hero-art{opacity:1;translate:0 0}body.motion-off .underline path{stroke-dashoffset:0}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}*,*:before,*:after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}.reveal{opacity:1;transform:none}.underline path{stroke-dashoffset:0}}
@media(min-width:1550px){.hero{min-height:950px;padding-top:180px}.hero-art{scale:1.08;transform-origin:left center}.hero-inner{min-height:650px}}
@media(max-width:1150px){.hero{padding-left:5%;padding-right:5%;min-height:810px}.hero h1{font-size:91px}.hero-art{scale:.84;transform-origin:left center;width:560px;margin-right:-100px}.hero-inner{grid-template-columns:1fr 1fr;min-height:560px;gap:0}.experience-inner{gap:45px}.orbital-visual{scale:.88}.nav-links{gap:22px}.hero-caption{bottom:0}.player-card{grid-template-columns:190px 1fr;gap:24px;padding:27px}.player-record{width:180px;height:180px}.player-record:before{inset:55px}.player-record:after{inset:85px}.record-player{height:210px}.tonearm{height:113px;right:-4px;top:13px}}
@media(max-width:850px){.site-header{top:17px;padding:0 5%}.nav{min-height:66px;padding:12px 12px 12px 22px}.brand{font-size:24px}.nav-links{font-size:13px;gap:18px}.motion-toggle{min-width:117px;padding:10px 13px;font-size:13px}.hero{padding-top:146px;min-height:735px}.hero h1{font-size:77px}.hero-description{font-size:15px;max-width:300px}.hero-art{scale:.69;width:560px;margin-right:-150px}.hero-inner{min-height:505px;grid-template-columns:.95fr 1fr}.hero-actions{gap:15px}.button{padding:11px 22px;font-size:14px}.play-link{font-size:13px}.hero-caption{font-size:10px}.hero-bottom{font-size:10px}.experience{padding:100px 6% 70px}.experience-inner{gap:25px}.experience-copy h2{font-size:44px}.orbital-visual{scale:.73;margin-left:-15px}.soundcheck-heading h2{font-size:47px}.soundcheck-heading p{font-size:14px;max-width:240px}.player-card{grid-template-columns:145px 1fr;gap:20px;padding:23px}.record-player{height:180px}.player-record{width:143px;height:143px}.player-record:before{inset:42px}.player-record:after{inset:67px}.tonearm{height:94px;width:38px;right:-5px;top:16px;border-width:7px}.source-label{display:none}.track-name{font-size:19px}.close{padding:85px 6%}.close-star{left:5%}.close-star.second{right:4%}}
@media(max-width:650px){html{scroll-padding-top:25px}.nav{position:relative;gap:12px}.nav-links{display:none;position:absolute;top:80px;left:0;right:0;border-radius:22px;background:var(--cream);padding:22px;flex-direction:column;align-items:stretch;box-shadow:0 20px 30px #160c2466;font-size:16px}.nav-links.open{display:flex}.nav-actions{display:flex;align-items:center;gap:9px}.mobile-menu{display:block}.motion-toggle{min-width:41px;width:41px;height:41px;padding:10px}.motion-toggle .motion-label{display:none}.hero{padding:143px 6% 45px;min-height:auto}.hero-inner{display:flex;flex-direction:column;align-items:stretch;min-height:0}.hero-copy{padding:0;z-index:8}.kicker{font-size:11px;letter-spacing:.15em}.hero h1{font-size:clamp(73px,16vw,102px);margin:25px 0 32px}.hero h1 .top-line{white-space:normal}.hero h1 .serif{font-size:1.13em;line-height:1.01;max-width:440px}.underline{bottom:-13px;width:80%}.hero-description{margin-top:30px;font-size:15px;max-width:330px}.hero-actions{gap:20px}.hero-art{height:600px;width:560px;scale:.60;align-self:center;transform-origin:top center;margin:47px -80px -210px}.hero-caption{display:none}.hero-bottom{padding-top:30px;font-size:9px;letter-spacing:.08em}.hero-bottom>span{max-width:190px}.art-cable{right:-17px}.marquee{margin-top:0;padding:14px 0;transform:rotate(-3deg) scale(1.04)}.marquee-group{font-size:31px;gap:22px}.marquee-track{gap:22px}.experience{padding:85px 7% 65px}.experience-inner{display:flex;flex-direction:column-reverse;gap:35px}.experience-copy h2{font-size:46px;max-width:400px}.experience-copy p{font-size:15px}.orbital-visual{max-width:360px;height:255px;scale:.74;transform-origin:center center;margin:-25px 0 -15px;flex-shrink:0}.sound-orbit:nth-child(3){width:440px;height:440px}.word-b{right:-12%}.word-a{left:-5%;top:-3%}.word-c{bottom:-7%}.soundcheck{padding:70px 6% 55px}.soundcheck-heading{display:block;margin-bottom:30px}.soundcheck-heading h2{font-size:46px}.soundcheck-heading p{margin-top:22px;max-width:310px;font-size:15px}.player-card{grid-template-columns:1fr;padding:26px 22px;gap:20px}.record-player{height:176px}.player-record{height:170px;width:170px}.player-record:before{inset:51px}.player-record:after{inset:80px}.tonearm{height:109px;right:calc(50% - 100px);top:0}.track-name{font-size:20px}.player-content{width:100%}.player-top{margin:0}.player-caption{font-size:12px}.volume-group input{width:53px}.choose-audio{padding:8px 12px;font-size:13px}.player-main-controls{gap:9px}.reset-demo{font-size:12px}.soundcheck-footnote{display:block;font-size:11px}.soundcheck-footnote span{display:block;margin-bottom:7px}.close{padding:80px 7% 65px}.close h2{font-size:57px;line-height:1.05}.close-star{width:34px;left:4%;top:15%}.close-star.second{width:25px;right:4%;top:70%}.footer{padding:30px 7%;flex-wrap:wrap;justify-content:space-between;gap:17px}.footer p{order:3;flex-basis:100%;font-size:11px}.footer-brand{font-size:21px}.close p{font-size:14px}}

/* Streamlit integration: preserve all Python analysis controls and data. */
.stApp{background:#2a1b3d;color:#fbf3f6}
[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 85% 40%,#44318d22,transparent 60%),#2a1b3d}
[data-testid="stHeader"]{background:transparent;height:0}
[data-testid="stToolbar"]{opacity:.45;transition:opacity .2s}
[data-testid="stToolbar"]:hover{opacity:1}
[data-testid="stMainBlockContainer"],.block-container{max-width:none!important;padding:0!important}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]{gap:0}
.motion-scene{position:relative;overflow:hidden;background:#2a1b3d}
.motion-scene .hero-art:hover{transform:perspective(1100px) rotateY(-3deg) rotateX(2deg)}
.motion-scene .hero-description{max-width:420px}
.motion-scene .motion-toggle{cursor:pointer;position:relative;font-size:14px;min-width:135px}
#aa-motion-pause{position:absolute;opacity:0;inset:0;width:100%;height:100%;margin:0;cursor:pointer}
.motion-toggle:has(input:focus-visible){outline:3px solid #e98074;outline-offset:5px}
.motion-off-label{display:none}
body:has(#aa-motion-pause:checked) .motion-scene *{animation-play-state:paused!important}
body:has(#aa-motion-pause:checked) .motion-on{display:none}
body:has(#aa-motion-pause:checked) .motion-off-label{display:inline}
body:has(#aa-motion-pause:checked) .hero-copy,body:has(#aa-motion-pause:checked) .hero-art{opacity:1;translate:0 0}
body:has(#aa-motion-pause:checked) .underline path{stroke-dashoffset:0}
.st-key-analysis-body{max-width:1340px;margin:0 auto;padding:42px 5% 48px}
.st-key-analysis-body [data-testid="stVerticalBlock"]{gap:1rem}
.st-key-analysis-body h1,.st-key-analysis-body h2,.st-key-analysis-body h3{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.045em;color:#fbf3f6}
.st-key-analysis-body h3{font-size:clamp(25px,2.5vw,35px);font-weight:600;margin-top:7px}
.st-key-analysis-body p,.st-key-analysis-body li{font-family:'DM Sans',sans-serif;font-size:16px;line-height:1.8}
.st-key-analysis-body [data-testid="stCaptionContainer"] p{font-size:14px;color:#c4b4d0;line-height:1.7}
.section-tag{color:#e98074;font-size:13px;font-weight:600;letter-spacing:.15em;text-transform:uppercase;margin-top:27px;margin-bottom:3px}
.note{border-left:3px solid #d83f87;background:#a081bb12;padding:15px 20px;border-radius:0 10px 10px 0;color:#ddcfe8;font-size:15px;line-height:1.8;margin:6px 0 16px}
[data-testid="stMetric"]{background:linear-gradient(145deg,#4c326449,#33204299);border:1px solid #8a6b9f50;border-radius:17px;padding:20px 22px;min-height:134px;box-shadow:0 8px 25px #160d2417}
[data-testid="stMetricLabel"]{color:#ccb9da;font-size:14px}
[data-testid="stMetricValue"]{color:#e98074;font-family:'Space Grotesk',sans-serif;font-size:36px;font-weight:600;letter-spacing:-.04em}
[data-testid="stMetric"] svg{color:#d83f87}
.stTabs{margin-top:8px}
.stTabs [data-baseweb="tab-list"]{gap:12px;overflow-x:auto!important;overflow-y:hidden!important;padding:10px 4px 14px;border-bottom:1px solid #9c80b245;scrollbar-width:thin;scrollbar-color:#72558b transparent}
.stTabs [data-baseweb="tab"]{font-family:'DM Sans',sans-serif;border-radius:30px;min-height:44px;white-space:nowrap;padding:10px 18px;color:#cdbbda;background:#39264b;border:1px solid #8f709d40;font-size:14px;font-weight:600}
.stTabs [data-baseweb="tab"]:hover{background:#54366c}
.stTabs [aria-selected="true"]{background:#d83f87!important;color:#fff8fb!important;border-color:#f0a2ca!important}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.stTabs [data-baseweb="tab-panel"]{padding-top:22px}
[data-testid="stPlotlyChart"]{border:1px solid #9879ad3a;border-radius:16px;padding:8px;background:linear-gradient(135deg,#40295655,#2e1e4010);overflow:hidden}
[data-baseweb="select"]>div,[data-baseweb="input"]>div{background:#38244c!important;border-color:#9a7aae66!important;border-radius:12px!important;color:#f7effb!important}
[data-baseweb="popover"]{color:#fbf3f6}
[data-baseweb="menu"]{background:#38244c!important}
[data-testid="stWidgetLabel"] p{font-size:14px!important;color:#e5d6ef}
.stButton>button,.stDownloadButton>button{border-radius:28px;border:1px solid #eab0cd;background:linear-gradient(140deg,#d83f87,#b52f75);color:#fbf3f6;padding:10px 23px;font-size:14px;font-weight:600;transition:transform .2s,box-shadow .2s;min-height:44px}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#f5c9dc;color:white;transform:translateY(-2px);box-shadow:0 8px 18px #13091d55}
.stDownloadButton>button{background:#44318d;border-color:#aa8fc9}
[data-testid="stFileUploaderDropzone"]{border:1px dashed #a68bbe88;border-radius:16px;background:#37234a}
[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden;border:1px solid #9a7bb047}
[data-testid="stExpander"]{border:1px solid #9a7bb047;border-radius:14px;background:#36234855}
[data-testid="stAudio"]{border:1px solid #9c7ab059;border-radius:30px;background:#fbf3f6;overflow:hidden}
.footer{margin:0;border-top:1px solid #9878ac33;max-width:none;padding:30px 6%}
.report-heading{margin:12px 0 8px;color:#c5b1d1;letter-spacing:.15em;font-size:12px;text-transform:uppercase}
.motion-scene p{margin-top:0}.motion-scene .star img{width:100%;height:100%}
@media(max-width:850px){.motion-scene .nav-links{gap:17px}.st-key-analysis-body{padding:32px 5%}.stTabs [data-baseweb="tab-list"]{gap:8px}.stTabs [data-baseweb="tab"]{padding:9px 15px;font-size:13px}}
@media(max-width:650px){.motion-scene .motion-toggle{min-width:112px;width:auto;height:40px;font-size:12px}.motion-scene .motion-label{display:inline}.st-key-analysis-body{padding:26px 5% 36px}.st-key-analysis-body h3{font-size:27px}.st-key-analysis-body p{font-size:15px}[data-testid="stMetric"]{min-height:106px;padding:16px 18px}[data-testid="stMetricValue"]{font-size:30px}.stTabs [data-baseweb="tab"]{font-size:13px;padding:8px 13px}.note{font-size:14px;padding:12px 16px}.motion-scene .brand{font-size:23px}.motion-scene .nav{padding-left:20px;gap:9px}.motion-scene .hero-actions{gap:17px}.motion-scene .hero-caption{display:none}}
</style>''')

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
        font=dict(family='DM Sans, sans-serif',color='#e5d8ef',size=14),height=height,
        margin=dict(l=26,r=24,t=40,b=48),colorway=['#e98074','#d83f87','#a4b3b6','#b6a0d2'],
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
st.html(r'''<div class="motion-scene"><header class="site-header">
<nav class="nav" aria-label="Main navigation">
<a class="brand" href="#home" aria-label="AudioAtlas home"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span>audioatlas<em>.</em></a>
<div class="nav-links" id="navLinks"><a href="?view=overview#analysis">Overview</a><a href="?view=listening#analysis">Listening room</a><a href="?view=notes#analysis">Study notes</a></div>
<label class="motion-toggle" for="aa-motion-pause" title="Pause or resume decorative animations"><input type="checkbox" id="aa-motion-pause" aria-label="Pause decorative animations"><span class="mini-eq" aria-hidden="true"><i></i><i></i><i></i></span><span class="motion-on">Motion on</span><span class="motion-off-label">Motion off</span></label></nav></header><section class="hero" id="home" aria-labelledby="heroTitle">
<div class="hero-inner">
<div class="hero-copy"><div class="kicker">Audio, in full colour.</div><h1 id="heroTitle"><span class="top-line">Hear the</span><span class="serif">pattern.<img class="underline" alt="" aria-hidden="true" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIGNsYXNzPSJ1bmRlcmxpbmUiIHZpZXdCb3g9IjAgMCA1NzAgMzAiIGFyaWEtaGlkZGVuPSJ0cnVlIj48cGF0aCBmaWxsPSJub25lIiBzdHJva2U9IiNlOTgwNzQiIHN0cm9rZS13aWR0aD0iMyIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBkPSJNNyA5QzE0MCAzMyAzODYgMzEgNTYyIDUiLz48L3N2Zz4="></span></h1><p class="hero-description">A place where sound takes shape.<br>Explore every voice. Discover the patterns.</p><div class="hero-actions"><a class="button button-pink" href="#analysis">Explore the analysis</a><a class="play-link" href="?view=listening#analysis"><span class="round" aria-hidden="true"><img width="12" height="14" alt="" aria-hidden="true" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxMiIgaGVpZ2h0PSIxNCIgdmlld0JveD0iMCAwIDEyIDE0IiBmaWxsPSIjZmJmM2Y2Ij48cGF0aCBkPSJNMiAxbDkgNi05IDZ6Ii8+PC9zdmc+"></span>Take a soundcheck</a></div><div class="hero-caption">Made to be heard. Designed to be felt.</div></div>
<div class="hero-art" id="heroArt" role="img" aria-label="An animated collage of a vinyl record, cassette tape and headphones in pink, lavender and coral">
<div class="art-orbit"></div><div class="back-card"></div>
<div class="vinyl-wrap"><div class="vinyl"><div class="vinyl-label"><span>AUDIOATLAS</span><small>IN FULL FREQUENCY</small></div></div></div>
<div class="sticker sticker-note">play it<br>your way.<small>NO RULES. JUST RHYTHM.</small></div>
<div class="star"><img  alt="" aria-hidden="true" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxMDAgMTAwIiBmaWxsPSIjZTk4MDc0Ij48cGF0aCBkPSJNNDcgMGg2djM1bDE4LTMwIDUgMy0xOCAzMUw4OSAyMWwzIDUtMzAgMThoMzV2Nkg2MmwzMCAxOC0zIDUtMzEtMTggMTggMzAtNSAzLTE4LTMwdjM1aC02VjU4TDI5IDg4bC01LTMgMTgtMzAtMzEgMTgtMy01IDMwLTE4SDN2LTZoMzVMOCAyNmwzLTUgMzEgMThMMjQgOGw1LTMgMTggMzB6Ii8+PC9zdmc+"></div>
<div class="cassette-wrap"><div class="cassette"><i class="cassette-screw screw-a"></i><i class="cassette-screw screw-b"></i><i class="cassette-screw screw-c"></i><i class="cassette-screw screw-d"></i><div class="tape-label"><div class="tape-heading">the sound of you.<span>SIDE A</span></div><div class="tape-window"><div class="reel"></div><div class="tape-strip"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div><div class="reel"></div></div><div class="tape-bottom-label"><span>AUDIOATLAS MIXTAPE</span><span>PLAY / REPEAT</span></div></div><div class="tape-base"><i></i><i></i><i></i><i></i></div></div></div>
<img class="headphones" alt="" aria-hidden="true" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIGNsYXNzPSJoZWFkcGhvbmVzIiB2aWV3Qm94PSIwIDAgMjQ1IDM0NSIgZmlsbD0ibm9uZSIgYXJpYS1oaWRkZW49InRydWUiPjxkZWZzPjxsaW5lYXJHcmFkaWVudCBpZD0iYXJjaCIgeDE9IjIwIiB5MT0iODAiIHgyPSIyMzAiIHkyPSIxNjAiIGdyYWRpZW50VW5pdHM9InVzZXJTcGFjZU9uVXNlIj48c3RvcCBzdG9wLWNvbG9yPSIjN2M2NTk5Ii8+PHN0b3Agb2Zmc2V0PSIuMTgiIHN0b3AtY29sb3I9IiNkOGM3ZWQiLz48c3RvcCBvZmZzZXQ9Ii4zNSIgc3RvcC1jb2xvcj0iI2E3OGFiYyIvPjxzdG9wIG9mZnNldD0iLjY0IiBzdG9wLWNvbG9yPSIjZjJlOWZhIi8+PHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjNzY1YTkxIi8+PC9saW5lYXJHcmFkaWVudD48bGluZWFyR3JhZGllbnQgaWQ9ImN1c2hpb24iIHgxPSIwIiB5MT0iMCIgeDI9IjEiIHkyPSIxIj48c3RvcCBzdG9wLWNvbG9yPSIjM2MyODRmIi8+PHN0b3Agb2Zmc2V0PSIuNSIgc3RvcC1jb2xvcj0iIzE3MTAxZiIvPjxzdG9wIG9mZnNldD0iMSIgc3RvcC1jb2xvcj0iIzQ3MzI1MyIvPjwvbGluZWFyR3JhZGllbnQ+PGxpbmVhckdyYWRpZW50IGlkPSJjdXAiIHgxPSIwIiB5MT0iMCIgeDI9IjEiIHkyPSIuNiI+PHN0b3Agc3RvcC1jb2xvcj0iI2IxOTNjYiIvPjxzdG9wIG9mZnNldD0iLjQiIHN0b3AtY29sb3I9IiNkOGM0ZTgiLz48c3RvcCBvZmZzZXQ9IjEiIHN0b3AtY29sb3I9IiM3NzU3OGQiLz48L2xpbmVhckdyYWRpZW50PjwvZGVmcz48cGF0aCBkPSJNMzUgMTg3VjExN0MzNSA4IDIxMCA4IDIxMCAxMTd2NzAiIHN0cm9rZT0iIzI5MWMzYSIgc3Ryb2tlLXdpZHRoPSIzMSIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIi8+PHBhdGggZD0iTTM1IDE4MFYxMTVDMzUgMTIgMjEwIDEyIDIxMCAxMTV2NjUiIHN0cm9rZT0idXJsKCNhcmNoKSIgc3Ryb2tlLXdpZHRoPSIyMyIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIi8+PHBhdGggZD0iTTQ4IDExMEM0OCAyMyAxOTcgMjMgMTk3IDExMCIgc3Ryb2tlPSIjNDAzMDRmIiBzdHJva2Utd2lkdGg9IjEyIiBzdHJva2UtbGluZWNhcD0icm91bmQiLz48cGF0aCBkPSJNMzIgMTU2djUwTTIxMyAxNTZ2NTAiIHN0cm9rZT0iI2UyZDRlZCIgc3Ryb2tlLXdpZHRoPSIxMCIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIi8+PHJlY3QgeD0iMTUiIHk9IjE4MyIgd2lkdGg9IjU2IiBoZWlnaHQ9IjExMiIgcng9IjI2IiBmaWxsPSJ1cmwoI2N1c2hpb24pIiB0cmFuc2Zvcm09InJvdGF0ZSgtNyA0MyAyMzkpIi8+PHJlY3QgeD0iNyIgeT0iMTk0IiB3aWR0aD0iMzkiIGhlaWdodD0iOTEiIHJ4PSIxOSIgZmlsbD0idXJsKCNjdXApIiB0cmFuc2Zvcm09InJvdGF0ZSgtNyAyNiAyMzkpIi8+PHBhdGggZD0iTTIyIDIwOGwtNCA1NSIgc3Ryb2tlPSIjZjBlNWY4IiBzdHJva2Utd2lkdGg9IjIiIG9wYWNpdHk9Ii41NSIvPjxyZWN0IHg9IjE3NSIgeT0iMTgzIiB3aWR0aD0iNTYiIGhlaWdodD0iMTEyIiByeD0iMjYiIGZpbGw9InVybCgjY3VzaGlvbikiIHRyYW5zZm9ybT0icm90YXRlKDcgMjAzIDIzOSkiLz48cmVjdCB4PSIyMDEiIHk9IjE5NCIgd2lkdGg9IjM5IiBoZWlnaHQ9IjkxIiByeD0iMTkiIGZpbGw9InVybCgjY3VwKSIgdHJhbnNmb3JtPSJyb3RhdGUoNyAyMjAgMjM5KSIvPjxwYXRoIGQ9Ik0yMjIgMjEwbDUgNTMiIHN0cm9rZT0iI2Y0ZWFmOSIgc3Ryb2tlLXdpZHRoPSIyIiBvcGFjaXR5PSIuNiIvPjxwYXRoIGQ9Ik0yMjUgMjg1YzUgMzQtMTIgMzUtMTUgNTUiIHN0cm9rZT0iI2M0YTlkMyIgc3Ryb2tlLXdpZHRoPSI0IiBzdHJva2UtbGluZWNhcD0icm91bmQiLz48L3N2Zz4=">
<img class="art-cable" alt="" aria-hidden="true" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIGNsYXNzPSJhcnQtY2FibGUiIHZpZXdCb3g9IjAgMCA1MDAgMjY1IiBmaWxsPSJub25lIiBhcmlhLWhpZGRlbj0idHJ1ZSI+PHBhdGggZD0iTTQ0MyAyYy01IDg1LTE3MCAyMy0xNjQgMTE2IDQgNjUtMTc1IDUxLTE5NCA5OS04IDIxIDcgMzUgMzUgMzVoODAiIHN0cm9rZT0iIzE3MGUyNCIgc3Ryb2tlLXdpZHRoPSIxMCIvPjxwYXRoIGQ9Ik00NDMgMGMtNSA4NS0xNzAgMjMtMTY0IDExNiA0IDY1LTE3NSA1MS0xOTQgOTktOCAyMSA3IDM1IDM1IDM1aDgwIiBzdHJva2U9IiNlOTgwNzQiIHN0cm9rZS13aWR0aD0iNSIvPjxwYXRoIGQ9Ik0yMDAgMjQ2djEyaDMwdi0xMnoiIGZpbGw9IiNjOGI3Y2YiLz48cGF0aCBkPSJNMjI4IDI0OGgyMHY4aC0yMHoiIGZpbGw9IiM4YTc1OWIiLz48L3N2Zz4=">
<div class="ribbon-sticker">a good kind of noise</div><img class="tiny-star" alt="" aria-hidden="true" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIGNsYXNzPSJ0aW55LXN0YXIiIHZpZXdCb3g9IjAgMCAxMDAgMTAwIiBmaWxsPSIjZmJmM2Y2IiBhcmlhLWhpZGRlbj0idHJ1ZSI+PHBhdGggZD0iTTUwIDBsOSAzNyA0MSAxMy00MSA5LTkgNDEtMTMtNDFMMCA1MGwzNy0xM3oiLz48L3N2Zz4=">
</div>
</div>
<div class="hero-bottom"><span>Sound, with a personality.</span><a href="#analysis" class="scroll-hint">Keep exploring<span class="scroll-line" aria-hidden="true"></span></a></div>
</section><div class="marquee"aria-hidden="true"><div class="marquee-track"><div class="marquee-group">SOUND <b>✦</b> <span class="outline">SHAPE</span> <b>✦</b> RHYTHM <b>✦</b> <span class="outline">VOICE</span> <b>✦</b> FEELING <b>✦</b></div><div class="marquee-group">SOUND <b>✦</b> <span class="outline">SHAPE</span> <b>✦</b> RHYTHM <b>✦</b> <span class="outline">VOICE</span> <b>✦</b> FEELING <b>✦</b></div></div></div></div>''')

with st.container(key="analysis-body"):
    st.html('<div id="analysis" style="scroll-margin-top:25px"></div>')
    cols=st.columns(4)
    for c,label,value in zip(cols,['Rekaman dianalisis','Speaker pada data uji','Akurasi DTW / test','Macro-F1 / test'],
        [f"{S['n_recordings']:,}",12,f"{S['dtw']['accuracy']:.1%}",f"{S['dtw']['macro_f1']:.3f}"]): c.metric(label,value)
    note('Hasil dari subset 3.000 rekaman AudioMNIST. Data uji berisi 600 rekaman dari 12 speaker yang tidak muncul pada data latih maupun validasi.')
    tab_labels=['01 / Overview','02 / Listening room','03 / Inside DTW','04 / Model report','05 / Tempo lab','06 / Study notes']
    requested_view=st.query_params.get('view','overview')
    view_index={'overview':0,'listening':1,'dtw':2,'model':3,'tempo':4,'notes':5}.get(requested_view,0)
    tabs=st.tabs(tab_labels,default=tab_labels[view_index])

    with tabs[0]:
        tag('THE COLLECTION');st.subheader('Satu angka, banyak cara mengucapkannya.')
        c1,c2=st.columns([1.25,1])
        with c1:
            chart(px.box(M,x='digit',y='duration_trimmed',color_discrete_sequence=['#e98074'],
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
                color_discrete_sequence=['#e98074','#e780ac','#a893df','#a4b3b6','#c6b1e7','#e9b29a','#8ebcbd','#eab6d1','#dfd8ea','#d1b3a4'],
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
                chart(go.Figure(go.Scatter(x=np.arange(len(y))[::8]/SR,y=y[::8],line_color='#e98074')).update_layout(xaxis_title='Waktu (detik)',yaxis_title='Amplitudo ternormalisasi'),key='wave')
            elif mode=='Log-Mel spectrogram':
                spec=librosa.power_to_db(librosa.feature.melspectrogram(y=y,sr=SR,n_fft=400,hop_length=160,n_mels=40,center=False),ref=np.max)
                chart(go.Figure(go.Heatmap(z=spec,x=np.arange(spec.shape[1])*.01,y=np.arange(40),colorscale=[[0,'#21142f'],[.35,'#44318d'],[.7,'#d83f87'],[1,'#e9b8a8']],colorbar_title='dB')).update_layout(xaxis_title='Waktu (detik)',yaxis_title='Mel band'),key='spec')
            else:
                chart(go.Figure(go.Heatmap(z=f.T,x=np.arange(len(f))*.01,y=np.arange(1,14),colorscale=[[0,'#44318d'],[.5,'#f2e9f3'],[1,'#d83f87']])).update_layout(xaxis_title='Waktu (detik)',yaxis_title='Koefisien MFCC'),key='mfcc')
        tag('TRY YOUR OWN');st.subheader('Apa angka dalam rekaman ini?')
        note('Gunakan satu angka 0–9 dalam bahasa Inggris, WAV mono/stereo, maksimal 10 detik. Model akan selalu memilih satu angka; hasilnya belum dapat dipakai untuk menolak suara di luar kelas atau sebagai probabilitas kepastian.')
        upload=st.file_uploader('Unggah WAV',type=['wav'],key='upload')
        use_selected=st.checkbox('Gunakan rekaman yang dipilih di atas',value=True)
        if st.button('Kenali angka',key='predict'):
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
                    chart(px.bar(rank,x='Angka',y='Jarak DTW minimum',color_discrete_sequence=['#e98074']),key='ranking')
                    st.caption(f"Referensi terdekat: {z['files'][best]}. Jarak yang lebih kecil berarti pola lebih dekat, bukan probabilitas.")
                except Exception as e: st.error(f'Audio belum bisa diproses: {e}')

    with tabs[2]:
        tag('THE ALIGNMENT');st.subheader('Dua ucapan, satu jalur penyelarasan.')
        x1,x2=st.columns(2)
        name1=x1.selectbox('Rekaman A',M.file.tolist(),index=0,key='align_a')
        candidates=M[(M.digit==int(M[M.file==name1].iloc[0].digit)) & (M.speaker!=M[M.file==name1].iloc[0].speaker)]
        name2=x2.selectbox('Rekaman B',M.file.tolist(),index=int(candidates.index[0]),key='align_b')
        if st.button('Lihat alignment',key='align'):
            ra=M[M.file==name1].iloc[0];rb=M[M.file==name2].iloc[0]
            ba=get_audio(ra.relative_path);bb=get_audio(rb.relative_path)
            if ba and bb:
                with st.spinner('Menyelaraskan dua urutan MFCC…'):
                    ya,_=preprocess(io.BytesIO(ba));yb,_=preprocess(io.BytesIO(bb));_,z=load_model(ROOT)
                    fa=(mfcc(ya)-z['mean'])/z['scale'];fb=(mfcc(yb)-z['mean'])/z['scale']
                    local,cumulative,path=dtw_alignment(fa,fb)
                l,r=st.columns(2)
                l.audio(ba);r.audio(bb)
                fig=go.Figure(go.Heatmap(z=local,colorscale=[[0,'#21142f'],[.35,'#44318d'],[.7,'#d83f87'],[1,'#e9b8a8']],colorbar_title='Biaya lokal'))
                fig.add_trace(go.Scatter(x=path[:,1],y=path[:,0],mode='lines',line=dict(color='#e98074',width=2),name='Warping path'))
                fig.update_layout(xaxis_title='Frame B',yaxis_title='Frame A')
                chart(fig,key='alignment',height=440)
                st.metric('Biaya kumulatif ÷ panjang jalur',f'{dtw_score(fa,fb):.3f}')
                note('Jalur yang membelok menunjukkan bagian ucapan yang diselaraskan pada waktu berbeda. Skor dihitung dengan mencari jalur berbiaya kumulatif minimum, lalu membaginya dengan panjang jalur tersebut.')
        pair=pd.read_csv(OUT/'pair_distances.csv');pair['Pasangan']=pair.same_digit.map({True:'Angka sama',False:'Angka berbeda'})
        chart(px.box(pair,x='Pasangan',y='dtw_distance',color='Pasangan',color_discrete_sequence=['#e98074','#d83f87'],points=False,labels={'dtw_distance':'Jarak DTW'}),key='pairs')
        st.caption('600 pasangan eksploratif dari train, selalu lintas speaker. Pasangan dapat berbagi rekaman; boxplot ini bersifat deskriptif.')

    with tabs[3]:
        tag('ON UNSEEN SPEAKERS');st.subheader('Bagaimana hasilnya pada suara baru?')
        compare=pd.DataFrame([dict(Metode='MFCC + DTW',**S['dtw']),dict(Metode='MFCC + Euclidean',**S['euclidean'])])
        c1,c2=st.columns([1,1])
        with c1:
            chart(px.bar(compare.melt(id_vars='Metode',var_name='Metrik',value_name='Skor'),x='Metrik',y='Skor',color='Metode',barmode='group',range_y=[0,1],color_discrete_sequence=['#e98074','#d83f87']),key='comparison')
        with c2:
            st.markdown(f"Akurasi DTW: **{S['dtw']['accuracy']:.2%}**; interval bootstrap klaster speaker 95%: **{S['dtw_accuracy_ci'][0]:.2%}–{S['dtw_accuracy_ci'][1]:.2%}**.")
            lo,hi=S['difference_ci']
            st.markdown(f"Selisih akurasi DTW − Euclidean: **{S['accuracy_difference']*100:+.2f} poin persentase**, interval 95% **[{lo*100:+.2f}, {hi*100:+.2f}]**.")
            st.markdown('Interval memperhitungkan pengelompokan 50 rekaman per speaker melalui 2.000 resampling speaker. Hanya 12 speaker uji; ketidakpastian generalisasi masih perlu diperhatikan.')
        model=st.selectbox('Confusion matrix',['DTW','Euclidean'],key='cm_model')
        cm=pd.read_csv(OUT/f"confusion_{model.lower()}.csv",index_col=0)
        chart(px.imshow(cm.to_numpy(),x=[str(i) for i in range(10)],y=[str(i) for i in range(10)],text_auto=True,color_continuous_scale=['#2a1b3d','#733264','#e98074'],labels=dict(x='Prediksi',y='Aktual',color='Jumlah')),key='cm',height=480)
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
        st.download_button('Unduh prediksi data uji',P.to_csv(index=False).encode(),'test_predictions.csv','text/csv')

    with tabs[4]:
        tag('A CONTROLLED EXPERIMENT');st.subheader('Kalau tempo berubah, apakah angka tetap terbaca?')
        tempo=pd.read_csv(OUT/'tempo_predictions.csv');ts=tempo.groupby('rate').correct.agg(['mean','count']).reset_index()
        ts['Kondisi']=ts.rate.map({.8:'0,8× / lebih lambat',1.:'1,0× / asli',1.2:'1,2× / lebih cepat'})
        chart(px.bar(ts,x='Kondisi',y='mean',text=ts['mean'].map(lambda v:f'{v:.1%}'),range_y=[0,1.05],color_discrete_sequence=['#e98074'],labels={'mean':'Akurasi'}),key='tempo')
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
        st.markdown('\n'.join(line.strip() for line in '''1. **Sampel seimbang:** 5 pengulangan acak per angka per speaker, seed 42; 3.000 dari 30.000 rekaman asli.
    2. **Pemisahan speaker:** 36 train, 12 validation, 12 test; 1.800 / 600 / 600 rekaman.
    3. **Preprocessing:** mono, resample 16 kHz, trim hening 30 dB, normalisasi puncak amplitudo.
    4. **Fitur:** 13 MFCC, 40 Mel bands, frame 25 ms dan hop 10 ms. Mean dan SD koefisien dihitung dari frame train saja.
    5. **Model:** exact DTW, biaya lokal Euclidean; 1-NN dengan 180 atau 360 referensi. Jumlah dipilih berdasarkan macro-F1 validation.
    6. **Pembanding:** interpolasi MFCC menjadi 64 frame + 1-NN Euclidean; referensi dan data uji sama.
    7. **Evaluasi:** accuracy, macro-F1, metrik per angka, confusion matrix, bootstrap klaster speaker, dan tempo terkontrol.'''.splitlines()))
        st.dataframe(M.groupby('split').agg(Rekaman=('file','count'),Penutur=('speaker','nunique')).reindex(['train','validation','test']),width='stretch')
        st.markdown('**Batas interpretasi.** Hanya angka bahasa Inggris yang diucapkan secara terpisah. Tidak mengukur transkripsi kalimat, angka bahasa Indonesia, atau performa pada semua mikrofon dan kondisi bising. Jarak model tidak menunjukkan confidence terkalibrasi.')
        st.markdown(f"**Provenance.** WAV asli dari [AudioMNIST](https://github.com/soerenab/AudioMNIST), commit `{S['source_commit']}`. Dataset yang ditautkan pada tugas: [Kaggle Audio MNIST](https://www.kaggle.com/datasets/sripaadsrinivasan/audio-mnist). Berkas unduhan dilengkapi manifest SHA-256. Lisensi sumber disertakan.")
        if (OUT/'executive_summary.md').exists():
            with st.expander('Baca executive summary lengkap'):
                st.markdown((OUT/'executive_summary.md').read_text())
        st.download_button('Unduh metadata analisis',M.to_csv(index=False).encode(),'metadata.csv','text/csv')
        st.download_button('Unduh ringkasan hasil',json.dumps(S,indent=2),'summary.json','application/json')


st.html('<footer class="footer"><span class="brand footer-brand">audioatlas<em>.</em></span><p>ALL THE VOICES. ALL THE PATTERNS.</p><a href="#home">Back to the top</a></footer>')
