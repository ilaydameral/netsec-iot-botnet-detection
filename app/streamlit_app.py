from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import streamlit as st
from src.netsec.demonstrator import ArtifactError,manifest,verify_inputs

st.set_page_config(page_title='NetSec | IoT araştırma demosu',page_icon='🛡️',layout='wide')
st.markdown('''<style>
/* Leave room for Streamlit's 3.75rem toolbar, including collapsed-sidebar views. */
.block-container {max-width:1240px;padding-top:5rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {border-right:1px solid #dfe7ed;}
.eyebrow {font-size:.76rem;letter-spacing:.14em;font-weight:750;color:#0b7c7d;margin:0 0 .7rem;}
.hero {background:linear-gradient(120deg,#102b40,#163e50);border-radius:18px;padding:2.1rem 2.4rem;color:#f6fbff;margin-bottom:1.6rem;}
.hero h1 {font-size:2.55rem;line-height:1.15;color:white;margin:.3rem 0 1rem;max-width:850px;}
.hero p {font-size:1.05rem;color:#d5e7ed;max-width:850px;margin:0;}
.hero .eyebrow {color:#79ded2;}
[data-testid="stMetric"] {background:white;border:1px solid #dfe7ed;border-radius:12px;padding:1rem 1.2rem;}
.smallnote {font-size:.86rem;color:#536877;line-height:1.6;}
[class*="st-key-metric-help-"] button {color:#12666a;border-color:#b9d8da;background-color:#f0f8f8;}
[class*="st-key-metric-help-"] button:hover {background-color:#e3f1f1;}
[class*="st-key-metric-help-"] button p {font-weight:650;}
</style>''',unsafe_allow_html=True)
try:
    m=manifest();verify_inputs(m)
except (ArtifactError,KeyError,ValueError) as exc:
    st.error(f'Uygulama kaynakları doğrulanamadı: {exc}')
    st.info('app/README.md içindeki kurulum ve varlık hazırlama adımlarını kontrol edin.')
    st.stop()
with st.sidebar:
    st.markdown('### 🛡️ NetSec')
    st.caption('IoT botnet araştırma demosu')
pages=[st.Page('pages/overview.py',title='Genel bakış',icon=':material/home:',default=True),
       st.Page('pages/data.py',title='Veri keşfi',icon=':material/dataset:',url_path='data'),
       st.Page('pages/detect.py',title='Toplu tahmin',icon=':material/monitoring:',url_path='detect'),
       st.Page('pages/results.py',title='Deney sonuçları',icon=':material/bar_chart:',url_path='results'),
       st.Page('pages/model_card.py',title='Model kartı',icon=':material/description:',url_path='model-card')]
page=st.navigation(pages)
with st.sidebar:
    st.divider()
    st.caption('Araştırma amaçlı • N-BaIoT')
    st.caption('Yerel tahmin · Sabit eşik: 0,5')
page.run()
