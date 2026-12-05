"""PhotoPick: image quality gallery, ranking, and enhancement studio."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import html
import streamlit as st
from photo_quality.core import analyze_image, rank_images, decode_image, encode_jpeg, enhance_studio
from photo_quality.deblur import richardson_lucy_luma
from photo_quality.export import build_export_zip
from photo_quality.ingest import load_uploads
from photo_quality.session import photo_selection_state

st.set_page_config(page_title="PhotoPick · Photo Studio", page_icon="📷", layout="wide")
# New uploads can invalidate a previous selection after sidebar widgets render.
# Reset risky widgets only at the beginning of the next Streamlit script pass.
if st.session_state.pop("reset_risky_controls_next_run", False):
    st.session_state["motion_deblur_enabled"] = False
    st.session_state["allow_risky_edits"] = False

st.markdown("""<style>
.block-container {max-width:1240px;padding-top:2.5rem;padding-bottom:4rem}
[data-testid="stAppViewContainer"] {background:#F8F5EE;color:#19233D}
[data-testid="stSidebar"] {background:#E2E8FF}
h1,h2,h3 {letter-spacing:-.045em;color:#19233D}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button {border-radius:12px;font-weight:650;min-height:44px}
[data-testid="stFileUploaderDropzone"] {border:1.5px dashed #2449DB;border-radius:20px;background:#fff;padding:1.4rem}
.pick-eyebrow {font-size:.72rem;letter-spacing:.16em;text-transform:uppercase;color:#2449DB;font-weight:750}
.pick-hero {padding:2rem 2.2rem;margin-bottom:1rem;background:#fff;border:1px solid #E2E8FF;border-radius:24px}
.pick-hero h1 {font-size:clamp(2rem,5vw,3.7rem);margin:.45rem 0;line-height:1.04;max-width:780px}
.pick-hero p {color:#4B5875;font-size:1.05rem;max-width:650px;margin-bottom:0}
.pick-winner {background:#E2E8FF;border:1px solid #C8D3FF;border-radius:18px;padding:1.3rem;margin-bottom:1rem;color:#19233D}
.pick-rank {font-size:.75rem;font-weight:750;color:#2449DB;letter-spacing:.08em}
[data-testid="stMetric"] {background:#fff;border-radius:16px;padding:14px;border:1px solid #E2E8FF}
[data-testid="stImage"] img {border-radius:16px}
[data-baseweb="tab-list"] {gap:8px;background:#fff;padding:6px;border-radius:14px;flex-wrap:wrap}
[data-baseweb="tab"] {padding:10px 18px;border-radius:10px;font-weight:650}
[data-baseweb="tab"][aria-selected="true"] {background:#E2E8FF;color:#2449DB}
[data-testid="stExpander"] {background:#fff;border-radius:14px}
@media(max-width:640px){.block-container{padding:1rem}.pick-hero{padding:1.2rem}[data-baseweb="tab"]{padding:8px 10px}}
</style>""", unsafe_allow_html=True)

def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

@st.cache_data
def sample_gallery():
    """Deterministic synthetic illustration of quality defects; not a real photo dataset."""
    h,w=540,800
    rng=np.random.default_rng(46)
    img=np.zeros((h,w,3),dtype=np.uint8)
    for y in range(h):
        img[y,:]=(int(210+25*y/h), int(170+45*y/h),int(75+55*y/h))
    cv2.circle(img,(620,120),65,(100,215,255),-1,cv2.LINE_AA)
    cv2.rectangle(img,(0,380),(w,h),(65,115,55),-1)
    for x in range(40,850,125):
        top=170+(x*7)%130
        cv2.rectangle(img,(x,top),(x+55,400),(95,135,125),-1)
        for yy in range(top+25,380,47):
            for xx in range(x+10,x+55,24):
                cv2.rectangle(img,(xx,yy),(xx+10,yy+22),(35,65,60),-1)
    cv2.ellipse(img,(220,390),(120,90),0,180,360,(30,105,20),-1)
    img=cv2.addWeighted(img,.97,rng.integers(0,255,size=img.shape,dtype=np.uint8),.03,0)
    return {
        "01 · Reference (synthetic)":img,
        "02 · Underexposed":np.clip(img.astype(np.float32)*.27,0,255).astype(np.uint8),
        "03 · Low contrast":np.clip(img.astype(np.float32)*.32+88,0,255).astype(np.uint8),
        "04 · Soft focus":cv2.GaussianBlur(img,(0,0),4),
        "05 · Overexposed":np.clip(img.astype(np.float32)*1.5+40,0,255).astype(np.uint8),
    }

st.markdown('<div class="pick-eyebrow">◉ &nbsp; PHOTOPICK. / PERSONAL PHOTO STUDIO</div>',unsafe_allow_html=True)
st.title("Every moment. Your best shot.")
st.write("Find, refine and keep the photos you love.")
st.caption("PHOTO CHECK   /   BEST SHOT   /   ENHANCEMENT STUDIO")
source=st.radio("Start a session",["Sample gallery","Upload photos"],horizontal=True,help="Try the sample or import one or more photos.")
uploads=st.file_uploader("Add photos from the same moment",type=["png","jpg","jpeg","webp","heic","heif"],accept_multiple_files=True,help="Select multiple similar photos from one session for the most useful comparison.") if source=="Upload photos" else []

if source=="Sample gallery":
    images=sample_gallery()
    st.info("This gallery uses **synthetic demonstration images**, not benchmark data. Upload your own photos for actual analysis.")
else:
    images,warnings=load_uploads([(file.name,file.getvalue()) for file in uploads or []])
    for warning in warnings:
        st.warning(warning)
    if not images:
        st.info("Upload JPEG, PNG, WebP, HEIC or HEIF photos (maximum 25 MB and 24 megapixels each).")
        st.stop()

records=rank_images(images)
names=list(images)
if st.session_state.get("photopick_selected") not in images:
    st.session_state.photopick_selected=records[0]["filename"]
    st.session_state["reset_risky_controls_next_run"]=True
    st.rerun()
selected=st.session_state.photopick_selected

a,b,c,d=st.columns(4)
a.metric("Photos",len(records))
b.metric("Best score",f"{records[0]['quality_score']:.0f}/100")
c.metric("Flagged",sum(bool(x["issues"]) for x in records))
d.metric("Selected rank",next(i for i,r in enumerate(records,1) if r["filename"]==selected))

check_tab,best_tab,studio_tab=st.tabs(["Photo Check","Best Shot","Enhancement Studio"])
with check_tab:
    st.subheader("Understand your photos")
    st.caption("Select any image to see its technical quality and detected issues.")
    check_name=st.selectbox("Photo to inspect",names,key="check_photo")
    check_record=next(r for r in records if r["filename"]==check_name)
    check_left,check_right=st.columns([2,1])
    with check_left:
        st.image(rgb(images[check_name]),use_container_width=True)
    with check_right:
        st.metric("Technical quality",f"{check_record['quality_score']:.1f}/100")
        st.write(", ".join(check_record["issues"]) or "No significant issues detected")
        st.caption("Sharpness, exposure and contrast are technical indicators, not artistic judgments.")
        st.button("Select for editing",key="check_edit",on_click=photo_selection_state,args=(st.session_state,check_name))
with best_tab:
    winner=records[0]
    st.markdown('<div class="pick-winner"><div class="pick-eyebrow">Top technical pick</div><strong>'+html.escape(winner["filename"])+'</strong> · '+f'{winner["quality_score"]:.1f}/100'+'<br>'+html.escape(", ".join(winner["issues"]) or "No significant issues detected")+'</div>',unsafe_allow_html=True)
    hero_left,hero_right=st.columns([2,1])
    with hero_left:
        st.image(rgb(images[winner["filename"]]),use_container_width=True)
    with hero_right:
        st.subheader("Your standout shot")
        st.write("Recommended using sharpness, exposure, contrast and quality penalties.")
        st.caption("Technical quality is not the same as artistic preference, expression or composition. You can choose any shot.")
    st.subheader("Compare finalists")
    finalists=st.multiselect("Choose up to three shots to compare", [r["filename"] for r in records],default=[r["filename"] for r in records[:min(3,len(records))]],max_selections=3)
    if finalists:
        for col,name in zip(st.columns(len(finalists)),finalists):
            with col:
                st.image(rgb(images[name]),caption=name,use_container_width=True)
                rec=next(r for r in records if r["filename"]==name)
                st.caption(f"{rec['quality_score']:.1f}/100")
    st.subheader("Compare your session")
    st.caption("Ranked from highest to lowest technical quality. Select a photo, then open the Enhancement Studio tab.")
    page_size=12
    pages=max(1,(len(records)+page_size-1)//page_size)
    page=st.selectbox("Gallery page",list(range(1,pages+1)),format_func=lambda p:f"{p} of {pages}") if pages>1 else 1
    first=(page-1)*page_size
    for start in range(first,min(first+page_size,len(records)),3):
        cols=st.columns(3)
        for offset,(col, record) in enumerate(zip(cols,records[start:min(start+3,first+page_size)])):
            name=record["filename"]
            with col:
                st.markdown(f'<div class="pick-rank">#{start+offset+1:02d} {" · TOP PICK" if start+offset==0 else ""}</div>',unsafe_allow_html=True)
                thumb=images[name]
                h,w=thumb.shape[:2]
                if max(h,w)>720:
                    scale=720/max(h,w)
                    thumb=cv2.resize(thumb,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
                st.image(rgb(thumb),use_container_width=True)
                st.write(f"**{name}** · {record['quality_score']:.1f}/100")
                st.caption(", ".join(record["issues"]) or "No significant issues")
                st.button("Selected ✓" if selected==name else "Open in studio",
                          disabled=selected==name,key="gallery_"+name,
                          use_container_width=True,
                          on_click=photo_selection_state,
                          args=(st.session_state,name))
    
with studio_tab:
    st.divider()
    st.subheader("Refine your favorite")
    st.caption("Choose a look and correction strength, then compare and download.")
    with st.container(border=True):
        st.subheader("Studio controls")
        preset=st.selectbox("Look",["Balanced","Natural","Vivid"])
        strength=st.slider("Correction strength",0,100,80,5)
        st.caption("Photos with uncertain detail (blur or low contrast) are preserved by default; these filters cannot reconstruct lost detail.")
        allow_blur_color=st.checkbox("Allow contrast edits despite uncertain detail",value=False,key="allow_risky_edits")
    
    original=images[selected]
    corrected,info=enhance_studio(original,intensity=strength/100,style=preset,allow_severe_blur_edit=allow_blur_color)
    if info.get("severe_blur_safeguard"):
        st.warning("Potentially unreliable detail (blur or low contrast). Original preserved by default; contrast adjustments could make it look worse.")
    with st.expander("Experimental motion deblur (manual kernel)",expanded=False):
        st.caption("Try Richardson–Lucy with an estimated motion direction/length. Incorrect settings can introduce halos and noise. This is not guaranteed recovery.")
        use_rl=st.checkbox("Preview motion deblur",value=False,key="motion_deblur_enabled")
        rl_length=st.slider("Motion length (pixels)",3,41,13,2)
        rl_angle=st.slider("Motion angle (degrees)",-90,90,0,5)
        rl_steps=st.slider("Deconvolution iterations",1,20,8)
        rl_blend=st.slider("Deblur blend",0,100,75,5)
    if use_rl:
        corrected=richardson_lucy_luma(original,rl_length,rl_angle,rl_steps,rl_blend/100)
        info=dict(info)
        info["after"]=analyze_image(corrected)
        info["applied"]=[f"Experimental Richardson–Lucy: length {rl_length}, angle {rl_angle}, iterations {rl_steps}"]
        info["mean_absolute_change"]=float(np.mean(np.abs(corrected.astype(np.float32)-original.astype(np.float32))))
    
    st.write(f"**{selected}** · {preset} · {strength}% strength")
    comparison=st.radio("Compare",["Side by side","Reveal slider","Difference map"],horizontal=True)
    if comparison=="Side by side":
        left,right=st.columns(2)
        left.image(rgb(original),caption="Before",use_container_width=True)
        right.image(rgb(corrected),caption="After",use_container_width=True)
    elif comparison=="Reveal slider":
        reveal=st.slider("Enhanced portion (%)",0,100,50)
        split=int(original.shape[1]*reveal/100)
        combo=original.copy()
        combo[:,:split]=corrected[:,:split]
        cv2.line(combo,(split,0),(split,original.shape[0]-1),(255,255,255),max(2,original.shape[1]//200))
        st.image(rgb(combo),caption="Enhanced (left) / Original (right)",use_container_width=True)
    else:
        diff=cv2.absdiff(original,corrected)
        boosted=np.clip(diff.astype(np.float32)*4,0,255).astype(np.uint8)
        left,right=st.columns(2)
        left.image(rgb(corrected),caption="Enhanced",use_container_width=True)
        right.image(rgb(boosted),caption="Pixel difference ×4",use_container_width=True)
    
    m1,m2,m3=st.columns(3)
    m1.metric("Mean pixel change",f"{info['mean_absolute_change']:.1f}/255")
    m2.metric("Brightness",f"{info['after']['brightness']:.1f}",f"{info['after']['brightness']-info['before']['brightness']:+.1f}")
    m3.metric("Heuristic score",f"{info['after']['quality_score']:.1f}",f"{info['after']['quality_score']-info['before']['quality_score']:+.1f}")
    st.caption("A larger pixel change or heuristic score is not proof of better perceived image quality.")
    st.write("**Issues:**",", ".join(info["before"]["issues"]) or "None")
    st.write("**Applied:**"," → ".join(info["applied"]) or "None")
    st.download_button("Download enhanced photo",encode_jpeg(corrected),file_name=Path(selected).stem+"_enhanced.jpg",mime="image/jpeg",type="primary")
    
st.divider()
st.subheader("Ranking details")
table=pd.DataFrame([{"Rank":i,"Photo":r["filename"],"Score":r["quality_score"],"Sharpness":r["sharpness"],
                     "Brightness":r["brightness"],"Contrast":r["contrast"],"Issues":", ".join(r["issues"]) or "None"}
                    for i,r in enumerate(records,1)])
st.dataframe(table,hide_index=True,use_container_width=True)
with st.expander("Download complete gallery"):
    st.caption("ZIP includes the exact selected preview (including experimental manual deblur if enabled). Other photos use the current Studio preset; motion settings are not reused on unrelated images.")
    selected_operations="; ".join(info.get("applied",[]))
    zip_bytes=build_export_zip(images,selected,corrected,preset,strength/100,
                               allow_blur_color,table.to_csv(index=False),selected_operations)
    st.download_button("Download ZIP with current preview, gallery outputs and manifest",
                       zip_bytes,file_name="photopick_results.zip",
                       mime="application/zip")
