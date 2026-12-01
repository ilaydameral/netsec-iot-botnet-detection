from __future__ import annotations
import hashlib
import json
import pandas as pd
import streamlit as st
from src.netsec.demonstrator import (ROOT,MAX_ROWS,MODEL_LABELS,DemoError,manifest,verified_json,verified_table,
                                    checked_path,device_table,model_metadata,example_bytes,parse_csv,predict_frame)


def label(text):
    st.markdown(f'<div class="eyebrow">{text}</div>',unsafe_allow_html=True)


def overview():
    st.markdown('''<div class="hero"><div class="eyebrow">NETWORK SECURITY · RESEARCH DEMONSTRATOR</div>
    <h1>IoT trafiğini incele.<br>Sonuçların sınırlarını gör.</h1>
    <p>Hazır modellerle N-BaIoT özelliklerinden toplu tahmin yapın; rastgele ve cihaz ayrık değerlendirmeleri aynı yerde karşılaştırın.</p></div>''',unsafe_allow_html=True)
    a,b,c=st.columns(3);a.metric('Fiziksel cihaz','9');b.metric('Sayısal özellik','115');c.metric('Kontrollü kayıt','481.047')
    st.write('')
    left,right=st.columns([1.35,1],gap='large')
    with left:
        st.subheader('Örnekten başlayın')
        st.write('32 gerçek N-BaIoT örneğini inceleyin veya aynı 115 özellik sütununu taşıyan kendi CSV dosyanızı yükleyin.')
        if st.button('Toplu tahmine geç',type='primary',icon=':material/arrow_forward:'):
            st.switch_page('pages/detect.py')
        st.caption('Örnek dosya, modellerin eğitiminde kullanılmayan cihaz 1 kayıtlarından seçildi.')
    with right:
        with st.container(border=True):
            st.markdown('**Bu demo neyi gösteriyor?**')
            st.write('• Kayıtlı RF ve XGBoost modelleriyle tahmin\n\n• Cihazlara göre hata ve başarı ölçüleri\n\n• Veri şeması, model kaynağı ve sınırlılıklar')
    st.divider();st.subheader('Yüksek skor, tek başına yeterli değil')
    st.write('Ana karşılaştırma model skorlarının yanında yanlış alarmları, kaçırılan saldırıları ve cihazlar arasındaki farklılıkları da gösterir. '
             'Tam test kapsamına geçildiğinde bazı model sıralamaları değişir; bu farklar küçük olduğundan genel üstünlük olarak yorumlanmaz.')
    st.info('Bu bir araştırma demosudur. Canlı ağ trafiği izlemez, paket yakalamaz ve otomatik engelleme yapmaz. '
            'N-BaIoT laboratuvar verisi üzerindeki sonuçlar gerçek ağlarda aynı başarıyı garanti etmez.')


def data_explorer():
    label('VERİYİ TANI');st.title('Veri keşfi');m=manifest();a=verified_json('data/manifests/e0-audit.json',m);d=device_table(m)
    c1,c2,c3=st.columns(3);c1.metric('Ham kayıt',f'{int(d.raw_rows.sum()):,}');c2.metric('Uygun kayıt',f'{int(d.eligible_rows.sum()):,}');c3.metric('Kontrollü karşılaştırma',f'{int(d.benchmark_rows.sum()):,}')
    st.caption('Uygun kayıtlar: cihaz/kaynak sınıfı içindeki birebir tekrarların temizlenmesinden sonraki nüfus. Ham veriler korunmuştur.')
    st.subheader('Kontrollü örneklemde normal ve botnet kayıtları')
    chart=d.set_index('device_id')[['benign','botnet']].rename(columns={'benign':'Normal','botnet':'Botnet'})
    st.bar_chart(chart,color=['#2e9f92','#d77455'],x_label='Cihaz kimliği',y_label='Kayıt sayısı')
    device=st.selectbox('Cihaz ayrıntısı',d.device_id.tolist(),format_func=lambda n:f'{n} · {m["devices"][str(n)]}')
    row=d[d.device_id==device].iloc[0];c1,c2,c3=st.columns(3)
    c1.metric('Kontrollü normal',f'{row.benign:,}');c2.metric('Kontrollü botnet',f'{row.botnet:,}');c3.metric('Tüm uygun kayıtlar',f'{row.eligible_rows:,}')
    st.dataframe(d.rename(columns={'device_id':'Cihaz','device':'Ad','raw_rows':'Ham kayıt','eligible_rows':'Uygun kayıt',
                                  'benchmark_rows':'Kontrollü kayıt','benign':'Normal','botnet':'Botnet'}),hide_index=True,width='stretch')
    st.warning('Bu oranlar laboratuvar veri kümesine ve örnekleme kuralına aittir; gerçek ağlardaki saldırı sıklığını temsil etmez.')
    with st.expander('Kaynak ve kullanım hakkı'):
        st.write('N-BaIoT · Meidan ve arkadaşları (2018) · CC BY 4.0')
        st.link_button('UCI veri kaynağı','https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot')
        st.write('Örnek CSV yalnızca 115 özellik içerir. Kaynak kimlikleri ve gerçek sınıflar ayrı köken kaydında tutulur; modele girdi olmaz.')


def detection():
    label('KAYITLI MODELLE ÇALIŞ');st.title('Toplu tahmin');m=manifest()
    st.write('115 N-BaIoT özelliğinden normal / botnet tahmini üretin. Dosya yapısı doğrulandıktan sonra kayıtlı model çalışır.')
    c1,c2=st.columns([1,1]);key=c1.selectbox('Model',['rf','xgb'],format_func=MODEL_LABELS.get,key='prediction_model')
    mode=c2.radio('Girdi kaynağı',['Örnek kayıtlar','CSV yükle'],horizontal=True,key='input_mode')
    source=model_metadata(key,m)
    st.caption(f'{MODEL_LABELS[key]} · Eğitim cihazları 2–9 · Eğitim dışında cihaz 1 · Karar eşiği 0,5')
    if mode=='Örnek kayıtlar':
        raw=example_bytes(m);st.info('32 örnek: cihaz 1’den 16 normal ve 16 botnet kaydı. Bu küçük örnek bir başarı ölçümü değildir.')
    else:
        upload=st.file_uploader('Özellik CSV dosyası',type=['csv'],help='UTF-8, virgülle ayrılmış, yalnızca 115 özellik sütunu. En fazla 20 MB / 10.000 satır.')
        raw=upload.getvalue() if upload is not None else None
    st.download_button('Örnek CSV indir',example_bytes(m),'nbaiot_example_32.csv','text/csv',icon=':material/download:',key='sample_download',on_click='ignore')
    fingerprint=hashlib.sha256(raw).hexdigest() if raw is not None else None
    token=(key,fingerprint)
    if st.session_state.get('prediction_token')!=token:
        st.session_state.pop('prediction_result',None);st.session_state.pop('prediction_receipt',None)
        st.session_state['prediction_token']=token
    parsed=None
    if raw is not None:
        try:
            parsed=parse_csv(raw,m['schema']['features'])
            st.success(f'Şema doğrulandı · {len(parsed.frame):,} kayıt · 115 özellik')
            if parsed.reordered:st.info('Sütunlar, kayıtlı modelin özgün özellik sırasına göre düzenlendi.')
            with st.expander('Girdi önizlemesi'):
                st.dataframe(parsed.frame.head(10),hide_index=True,width='stretch')
        except DemoError as exc:st.error(str(exc))
    else:st.info('Başlamak için bir CSV dosyası seçin veya örnek kayıtları kullanın.')
    if st.button('Tahminleri üret',type='primary',disabled=parsed is None,icon=':material/play_arrow:'):
        try:
            with st.spinner('Kayıtlı model çalışıyor…'):
                result,receipt=predict_frame(parsed.frame,key,m,parsed.input_sha256)
            st.session_state['prediction_result']=result;st.session_state['prediction_receipt']=receipt
        except DemoError as exc:st.error(str(exc))
    result=st.session_state.get('prediction_result')
    if result is not None:
        receipt=st.session_state['prediction_receipt'];st.subheader('Tahmin sonuçları')
        c1,c2,c3=st.columns(3);c1.metric('Toplam kayıt',len(result));c2.metric('Normal tahmini',int((result.prediction==0).sum()));c3.metric('Botnet tahmini',int((result.prediction==1).sum()))
        view=result[['row_number','predicted_class','probability_botnet']].rename(columns={'row_number':'Satır','predicted_class':'Tahmin','probability_botnet':'Botnet model çıktısı'})
        st.dataframe(view,hide_index=True,width='stretch',column_config={'Botnet model çıktısı':st.column_config.NumberColumn(format='%.6f')})
        st.caption(f'Çıktı kaynağı: {receipt["run_id"]} · Model doğrulaması: {receipt["model_sha256"][:12]}…')
        left,right=st.columns(2)
        left.download_button('Tahmin CSV indir',result.to_csv(index=False).encode('utf-8'),'netsec_predictions.csv','text/csv',type='primary',on_click='ignore')
        right.download_button('Model ve işlem kaydı indir',json.dumps(receipt,indent=2,ensure_ascii=False).encode('utf-8'),'netsec_prediction_receipt.json','application/json',on_click='ignore')
    st.caption('Model çıktısı kalibre edilmiş güven düzeyi değildir. Her çıktı CSV’si model kimliği, dosya özeti, şema ve eşik içerir. '
               'Uygulama yüklenen CSV’yi proje klasörüne kaydetmez.')


def results():
    label('KAYITLI DENEY KANITLARI');st.title('Deney sonuçları');m=manifest()
    st.write('Görünüm kayıtlı sonuç dosyalarından okunur. Ana deneyler ve sonradan yapılan keşifsel incelemeler ayrı gösterilir.')
    core,full,exploratory=st.tabs(['Ana karşılaştırma','Tam test duyarlılığı','Keşifsel özellik seçimi'])
    with core:
        summary=verified_table('results/tables/protocol_summary_seed42.csv',m)
        learned=summary[summary.model!='dummy'];chart=learned.pivot(index='model',columns='protocol',values='median_macro_f1').rename(columns={'E1':'Rastgele','E2':'Cihaz ayrık'})
        st.subheader('Cihaz medyanı macro-F1');st.bar_chart(chart,color=['#2e9f92','#254b6b'],y_label='Macro-F1',stack=False)
        st.caption('Her protokol 9 fiziksel cihazla özetlenir. Skorlar tavana yakındır; küçük sıralama farkları büyük üstünlük değildir.')
        display=summary.copy();display['median_fpr']*=100
        st.dataframe(display.rename(columns={'model':'Model','protocol':'Protokol','median_macro_f1':'Medyan F1','min_macro_f1':'En düşük F1',
                                            'median_fpr':'Medyan FPR (%)','median_botnet_recall':'Medyan saldırı yakalama'})[
                     ['Model','Protokol','Medyan F1','En düşük F1','Medyan FPR (%)','Medyan saldırı yakalama']],hide_index=True,width='stretch',
                     column_config={col:st.column_config.NumberColumn(format='%.6f') for col in ['Medyan F1','En düşük F1','Medyan FPR (%)','Medyan saldırı yakalama']})
        d=verified_table('results/tables/device_metrics_seed42.csv',m)
        c1,c2=st.columns(2);model=c1.selectbox('Cihaz sonuçları için model',['rf','xgb','dt','lr','dummy'],format_func=lambda n:MODEL_LABELS.get(n,n.upper()))
        device=c2.selectbox('İncelenecek cihaz',list(range(1,10)),index=7,format_func=lambda n:f'{n} · {m["devices"][str(n)]}')
        per=d[(d.model==model)&(d.device_id==device)];st.dataframe(per[['protocol','macro_f1','fpr','botnet_recall','tn','fp','fn','tp']],hide_index=True,width='stretch')
        st.caption('Bu ayrıntı tablosunda oranlar 0–1 aralığındadır. FP: yanlış alarm; FN: kaçırılan saldırı.')
        rel='results/figures/median_gap_ci_seed42.png';st.image(str(checked_path(rel,m['inputs'][rel])),caption='Dokuz eşlenmiş cihazın medyan farkı ve %95 bootstrap aralığı. Sıfırı içeren aralık eşdeğerlik kanıtı değildir.',width='stretch')
        st.download_button('Ana özet tablosunu indir',summary.to_csv(index=False).encode(),'protocol_summary_seed42.csv','text/csv',on_click='ignore')
    with full:
        st.subheader('Modeller aynı; test kapsamı daha geniş')
        st.write('45 kayıtlı değerlendirme, model başına toplam 6.904.827 uygun kaydı kapsar. Eğitimli modeller değişmez; yeni eğitim yapılmaz. '
                 'Tam testler kontrollü test kayıtlarını içerir, bağımsız yeni bir veri kümesi değildir.')
        fullsummary=verified_table('results/tables/e2s/model_summary.csv',m);st.dataframe(fullsummary,hide_index=True,width='stretch')
        comp=verified_table('results/tables/e2s/device_comparison.csv',m);c=comp[(comp.device_id==8)&comp.model.isin(['rf','xgb'])]
        st.subheader('Cihaz 8: yanlış alarmlar')
        cols=st.columns(2)
        for box,(_,r) in zip(cols,c.iterrows()):box.metric(MODEL_LABELS[r.model],f'{100*r.full_fpr:.4f}% FPR',f'{int(r.full_fp)} yanlış alarm',delta_color='off')
        st.caption('Test sınıf oranları ve sınıf içi bileşim değişir. Bu karşılaştırma gerçek ağ yaygınlığı veya tek başına nedensel bir etki göstermez.')
    with exploratory:
        st.subheader('Sınırlı pilotlar');st.info('Bu analizler ana sonuçlar görüldükten sonra yapıldı. Ana hipotezlerin yerine geçmez.')
        p=verified_table('results/tables/selector-pilot/comparison.csv',m);g=verified_table('results/tables/selector-guard/comparison.csv',m)
        st.write('İlk seçim pilotu:');st.dataframe(p[['method','features','validation_macro_f1','validation_fp','validation_fn']],hide_index=True,width='stretch')
        st.write('Eşit boyutlu koruma deneyi:');st.dataframe(g[['method','features','validation_macro_f1','validation_fp','validation_fn']],hide_index=True,width='stretch')
        st.caption('Her iki pilotta cihaz 3–9 eğitim, cihaz 2 doğrulama, cihaz 1 dışarıdadır. Koruma, sorunlu puan seçimini iyileştirmiş; rastgele 21 özelliği geçememiştir. Özgünlük veya genel üstünlük kanıtlanmamıştır.')


def model_card():
    label('KAYNAK VE SINIRLILIKLAR');st.title('Model kartı');m=manifest()
    key=st.selectbox('İncelenecek model',['rf','xgb'],format_func=MODEL_LABELS.get);r=model_metadata(key,m)
    st.subheader(MODEL_LABELS[key]);st.write('Amaç: önceden çıkarılmış N-BaIoT özellikleriyle araştırma amaçlı ikili sınıflandırma.')
    st.dataframe(pd.DataFrame({'Alan':['Kaynak deney','Eğitim cihazları','Eğitim kayıtları','Dışarıda tutulan cihaz','Özellik sayısı','Eşik','Eğitim tohumu'],
                              'Değer':[r['run_id'],'2, 3, 4, 5, 6, 7, 8, 9',f'{r["training_rows"]:,}','1 · Danmini Doorbell','115','≥ 0,5 → botnet','42']}),hide_index=True,width='stretch')
    st.warning('Bu, tüm cihazlarla yeniden eğitilmiş bir ürün modeli değildir. Önceden kaydedilmiş cihaz-1 LODO modeli bu demoda aynen kullanılır. '
               'Diğer cihazlar eğitimde bulunduğundan, bu cihazlardan yüklenen kayıtlar yeni-cihaz testi sayılmaz.')
    st.markdown('**Desteklenen girdi:** UTF-8 CSV, tam 115 özgün özellik sütunu ve sonlu sayısal değerler. Sütun sırası düzenlenebilir; '
                'eksik/ek sütunlar ve boş değerler reddedilir. Kimlik, gerçek etiket ve dosya yolu girdi olarak kullanılmaz.')
    st.markdown('**Sınırlılıklar:** 2018 laboratuvar verisi; yalnızca 9 fiziksel cihaz; eğitim/test arasında aynı özellik vektörleri bulunabilir. '
                'Zamansal bağımsızlık, güncel saldırılara dayanıklılık, sıfırıncı gün tespiti veya gerçek ağ performansı kanıtlanmaz. '
                'Model çıktıları kalibre edilmiş güven düzeyi değildir.')
    st.markdown('**Veri kaynağı:** Meidan ve arkadaşları, N-BaIoT (2018), UCI, CC BY 4.0. '
                '[Veri kaynağı](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot).')
    with st.expander('Özgün model kaydı ve şema'):
        st.json({'run_id':r['run_id'],'model_sha256':r['model_sha256'],'schema_sha256':r['schema_sha256'],
                 'parameters':r['explicit_model_parameters'],'package_versions':r['packages']})
        st.dataframe(pd.DataFrame({'Özellik':m['schema']['features']}),hide_index=True,width='stretch')
    st.download_button('Model kartını indir',(ROOT/'app/MODEL_CARD.md').read_bytes(),'NetSec_Model_Card.md','text/markdown',on_click='ignore')
