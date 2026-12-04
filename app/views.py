from __future__ import annotations
import hashlib
import json
import altair as alt
import pandas as pd
import streamlit as st
from src.netsec.demonstrator import (ROOT,MAX_ROWS,MODEL_LABELS,DemoError,manifest,verified_json,verified_table,
                                    checked_path,device_table,model_metadata,example_bytes,parse_csv,predict_frame)


SINGLE_EXAMPLE_MODE = 'Tek kayıt deneyi'
DISAGREEMENT_EXAMPLE = 'disagreement'
PROTOCOL_COLORS = ['#7189a6', '#3d536f']


def label(text):
    st.markdown(f'<div class="eyebrow">{text}</div>',unsafe_allow_html=True)


def overview():
    m = manifest()
    devices = device_table(m)
    summary = verified_table('results/tables/protocol_summary_seed42.csv', m)
    benchmark_size = f'{devices.benchmark_rows.sum():,}'.replace(',', '.')
    st.html(ROOT / 'app' / 'overview.css')

    with st.container(key='overview-hero'):
        intro, stats = st.columns([3, 1], gap=None)
        with intro.container(key='overview-copy'):
            st.html('''<div class="overview-intro">
                <p class="eyebrow">N-BAIoT · IoT BOTNET TESPİTİ</p>
                <h1>Model, daha önce görmediği bir IoT cihazında nasıl performans gösteriyor?</h1>
                <p class="overview-lead">Aynı veri kümesinde rastgele kayıt bölmesi ve bir cihazı tamamen
                eğitim dışında bırakan LODO testini karşılaştırın.</p>
            </div>''')
            with st.container(horizontal=True, gap='small'):
                open_case = st.button('Cihaz 8’i incele', type='primary', icon=':material/arrow_forward:')
                try_example = st.button('Tek kayıt dene', icon=':material/play_arrow:')
        stats.html(f'''<dl class="overview-stats">
                <div><dt>Fiziksel cihaz</dt><dd>{len(devices)}</dd></div>
                <div><dt>Kontrollü kayıt</dt><dd>{benchmark_size}</dd></div>
                <div><dt>Model</dt><dd>{summary.model.nunique()}</dd></div>
        </dl>''')
        if try_example:
            st.session_state['input_mode'] = SINGLE_EXAMPLE_MODE
            st.switch_page('pages/detect.py')

    st.html('''<section class="overview-methods" aria-labelledby="overview-method-title">
        <h2 id="overview-method-title">Eğitim ve test nasıl ayrıldı?</h2>
        <div class="overview-method-grid">
            <article class="overview-method">
                <h3>Rastgele bölme <small>E1</small></h3>
                <p>Aynı cihazın farklı kayıtları eğitim ve test tarafında yer alabilir.</p>
                <div class="overview-split overview-split-random" aria-hidden="true"><span></span><span></span></div>
                <div class="overview-split-labels"><span>%80 eğitim</span><span>%20 test</span></div>
            </article>
            <article class="overview-method">
                <h3>Cihaz ayrık test (LODO) <small>E2</small></h3>
                <p>Her turda bir cihazın tüm kontrollü kayıtları test için ayrılır.</p>
                <div class="overview-split overview-split-lodo" aria-hidden="true">'''
            + '<span></span>' * len(devices)
            + f'''</div>
                <div class="overview-split-labels"><span>{len(devices) - 1} cihaz eğitimde</span><span>1 cihaz testte</span></div>
            </article>
        </div>
    </section>''')

    case = controlled_device_eight(verified_table('results/tables/device_metrics_seed42.csv', m))
    models = case.set_index('model').loc[list(MODEL_LABELS)]
    benign_count = f"{models.iloc[0]['benign_n']:,}".replace(',', '.')
    cards = ''.join(
        f'<div><dt>{MODEL_LABELS[model]}</dt><dd>{int(row.fp)}</dd>'
        f'<dd class="overview-case-rate">%{100 * row.fpr:.4f} yanlış alarm oranı</dd></div>'
        for model, row in models.iterrows()
    )
    with st.container(key='overview-case'):
        st.html(f'''<div class="overview-case-copy">
            <p class="eyebrow">KONTROLLÜ LODO · CİHAZ 8</p>
            <h2>Cihaz 8’de kaç yanlış alarm çıktı?</h2>
            <p>Her iki model de aynı {benign_count} normal kayıtta test edildi.</p>
            <dl class="overview-case-metrics">{cards}</dl>
        </div>''')
        open_matrices = st.button('Karışıklık matrislerini aç', icon=':material/arrow_forward:')

    if open_case or open_matrices:
        st.session_state['device_eight_coverage'] = 'Kontrollü LODO'
        st.session_state['device_eight_matrices_visible'] = open_matrices
        st.switch_page('pages/results.py')

    st.caption('Araştırma demosu · N-BaIoT laboratuvar kayıtları ve kayıtlı deney sonuçları.')


def data_explorer():
    label('VERİYİ TANI');st.title('Veri keşfi');m=manifest();a=verified_json('data/manifests/e0-audit.json',m);d=device_table(m)
    c1,c2,c3=st.columns(3);c1.metric('Ham kayıt',f'{int(d.raw_rows.sum()):,}');c2.metric('Uygun kayıt',f'{int(d.eligible_rows.sum()):,}');c3.metric('Kontrollü karşılaştırma',f'{int(d.benchmark_rows.sum()):,}')
    st.caption('Uygun kayıtlar: cihaz/kaynak sınıfı içindeki birebir tekrarların temizlenmesinden sonraki nüfus. Ham veriler korunmuştur.')
    st.subheader('Kontrollü örneklemde normal ve botnet kayıtları')
    chart=d.set_index('device_id')[['benign','botnet']].rename(columns={'benign':'Normal','botnet':'Botnet'})
    st.bar_chart(chart,color=['#516f95','#a77951'],x_label='Cihaz kimliği',y_label='Kayıt sayısı')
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


def example_decision(prediction):
    is_botnet = prediction['prediction'] == 1
    predicted_label = 'Botnet' if is_botnet else 'Normal'
    score = float(prediction['probability_botnet'])
    threshold = float(prediction['threshold'])
    score_text = f'{score:.6f}'
    if round(score, 6) == threshold and score != threshold:
        score_text = str(score)
    score_text = score_text.replace('.', ',')
    threshold_text = str(threshold).replace('.', ',')
    return predicted_label, score_text, threshold_text, '≥' if is_botnet else '<'


def show_example_decision(prediction, title, actual_label):
    predicted_label, score_text, threshold_text, comparison = example_decision(prediction)
    with st.container(border=True, key='example-decision'):
        st.subheader(f'Tahmin sonucu · {title}')
        c1, c2, c3 = st.columns(3)
        c1.metric('Botnet skoru', score_text)
        c2.metric('Karar eşiği', threshold_text)
        c3.metric('Modelin tahmini', predicted_label)
        with st.expander('Karar nasıl oluştu?'):
            st.markdown(f'**{score_text} {comparison} {threshold_text} → {predicted_label}**')
            st.write('Botnet skoru eşiğe eşit veya eşik üzerindeyse Botnet, altında kalıyorsa Normal sınıfı seçilir.')
        if st.toggle('Gerçek etiketi göster', key='show_single_example_label'):
            actual_class = 'Botnet' if actual_label == 1 else 'Normal'
            message = f'Gerçek etiket **{actual_class}**. '
            if prediction['prediction'] == actual_label:
                st.success(message + 'Tahmin veri kümesi etiketiyle eşleşti.')
            else:
                st.warning(message + 'Tahmin veri kümesi etiketinden farklı.')


def show_example_comparison(result, receipts, title, actual_label):
    st.subheader(f'İki modelin tahmini · {title}')
    st.caption('İki model de aynı kaydın 115 özelliğini ve 0,5 karar eşiğini kullanır.')
    reveal = st.toggle('Gerçek etiketi göster', key='show_comparison_label')
    if reveal:
        st.markdown(f'**Gerçek etiket · {"Botnet" if actual_label == 1 else "Normal"}**')
    for col, (_, row) in zip(st.columns(2), result.iterrows(), strict=True):
        with col.container(border=True):
            model = row['model']
            predicted, score, threshold, comparison = example_decision(row)
            st.markdown(f'**{MODEL_LABELS[model]}**')
            st.metric('Modelin tahmini', predicted)
            st.markdown(f'Botnet skoru **{score} {comparison} {threshold}**')
            if reveal:
                if row['prediction'] == actual_label:
                    st.success('Tahmin gerçek etiketle eşleşti.')
                else:
                    st.warning('Model botnet kaydını kaçırdı.' if actual_label == 1 else 'Model yanlış alarm üretti.')
            st.caption(receipts[model]['run_id'])


def detection():
    label('KAYITLI MODELLE ÇALIŞ');st.title('Toplu tahmin');m=manifest()
    st.write('115 N-BaIoT özelliğinden normal / botnet tahmini üretin. Dosya yapısı doğrulandıktan sonra kayıtlı model çalışır.')
    c1,c2=st.columns([1,1]);key=c1.selectbox('Model',['rf','xgb'],format_func=MODEL_LABELS.get,key='prediction_model')
    mode = c2.radio('Girdi kaynağı', ['Örnek kayıtlar', SINGLE_EXAMPLE_MODE, 'CSV yükle'],
                    horizontal=True, key='input_mode')
    source=model_metadata(key,m)
    st.caption(f'{MODEL_LABELS[key]} · Eğitim cihazları 2–9 · Eğitim dışında cihaz 1 · Karar eşiği 0,5')
    sample = example_bytes(m)
    example_number = None
    if mode == SINGLE_EXAMPLE_MODE:
        records = verified_json('app/assets/example_provenance.json', m)['records']
        lines = sample.splitlines(keepends=True)
        if not records or len(lines) != len(records) + 1:
            st.error('Örnek kayıtların etiket listesi kaynak CSV ile eşleşmiyor.')
            st.stop()
        example_number = st.selectbox('Örnek kayıt', [DISAGREEMENT_EXAMPLE, *range(1, len(records) + 1)], index=1,
                                      format_func=lambda number: 'Modellerin ayrıştığı örnek'
                                      if number == DISAGREEMENT_EXAMPLE else f'Kayıt {number}',
                                      key='single_example_row')
        st.caption('Seçilen N-BaIoT kaydının 115 özelliğiyle bir tahmin çalıştırın. Gerçek etiketi tahminden sonra açabilirsiniz.')
        if example_number == DISAGREEMENT_EXAMPLE:
            example_title = 'Modellerin ayrıştığı örnek'
            path = 'app/assets/comparison_example.csv'
            raw = checked_path(path, m['inputs'][path]).read_bytes()
            actual_label = verified_json('app/assets/comparison_example_provenance.json', m)['record']['binary_label']
            st.caption('Cihaz 1’in ayrılmış test verisinden seçilen tek kayıt. Cihaz genelindeki sonuçlar Deney sonuçları sayfasındadır.')
        else:
            example_title = f'Kayıt {example_number}'
            raw = lines[0] + lines[example_number]
            actual_label = records[example_number - 1]['binary_label']
    elif mode == 'Örnek kayıtlar':
        raw = sample
        st.info('32 örnek: cihaz 1’den 16 normal ve 16 botnet kaydı. Bu küçük örnek bir başarı ölçümü değildir.')
    else:
        upload=st.file_uploader('Özellik CSV dosyası',type=['csv'],help='UTF-8, virgülle ayrılmış, yalnızca 115 özellik sütunu. En fazla 20 MB / 10.000 satır.')
        raw=upload.getvalue() if upload is not None else None
    st.download_button('Örnek CSV indir',sample,'nbaiot_example_32.csv','text/csv',icon=':material/download:',key='sample_download',on_click='ignore')
    fingerprint=hashlib.sha256(raw).hexdigest() if raw is not None else None
    token = (key, mode, example_number, fingerprint)
    if st.session_state.get('prediction_token')!=token:
        st.session_state.pop('prediction_result',None);st.session_state.pop('prediction_receipt',None)
        st.session_state['prediction_token']=token
    parsed=None
    if raw is not None:
        try:
            parsed=parse_csv(raw,m['schema']['features'])
            if example_number is not None and len(parsed.frame) != 1:
                raise DemoError('Tek kayıt görünümünde bir veri satırı bekleniyor.')
            st.success(f'Şema doğrulandı · {len(parsed.frame):,} kayıt · 115 özellik')
            if parsed.reordered:st.info('Sütunlar, kayıtlı modelin özgün özellik sırasına göre düzenlendi.')
            with st.expander('Girdi önizlemesi'):
                st.dataframe(parsed.frame.head(10),hide_index=True,width='stretch')
        except DemoError as exc:st.error(str(exc))
    else:st.info('Başlamak için bir CSV dosyası seçin veya örnek kayıtları kullanın.')
    run_label = 'Tahmini çalıştır' if example_number is not None else 'Tahminleri üret'
    with st.container(horizontal=True):
        run_pair = example_number is not None and st.button('İki modeli karşılaştır',
                       type='primary' if example_number == DISAGREEMENT_EXAMPLE else 'secondary',
                       disabled=parsed is None, icon=':material/compare_arrows:')
        run_one = st.button(run_label, type='secondary' if example_number == DISAGREEMENT_EXAMPLE else 'primary',
                            disabled=parsed is None, icon=':material/play_arrow:')
    if run_one or run_pair:
        try:
            with st.spinner('Kayıtlı model çalışıyor…'):
                if run_pair:
                    frames, receipts = [], {}
                    for model in MODEL_LABELS:
                        prediction, receipts[model] = predict_frame(parsed.frame, model, m, parsed.input_sha256)
                        frames.append(prediction.assign(model=model))
                    result = pd.concat(frames, ignore_index=True)
                    receipt = {'models': receipts, 'input_sha256': parsed.input_sha256}
                else:
                    result, receipt = predict_frame(parsed.frame, key, m, parsed.input_sha256)
            if example_number == DISAGREEMENT_EXAMPLE:
                receipt['example_asset'] = 'app/assets/comparison_example.csv'
            elif example_number is not None:
                receipt['example_row_number'] = example_number
            st.session_state['prediction_result']=result;st.session_state['prediction_receipt']=receipt
        except DemoError as exc:st.error(str(exc))
    result=st.session_state.get('prediction_result')
    if result is not None:
        receipt = st.session_state['prediction_receipt']
        if 'models' in receipt:
            show_example_comparison(result, receipt['models'], example_title, actual_label)
        elif example_number is not None:
            show_example_decision(result.iloc[0], example_title, actual_label)
        else:
            st.subheader('Tahmin sonuçları')
            c1,c2,c3=st.columns(3);c1.metric('Toplam kayıt',len(result));c2.metric('Normal tahmini',int((result.prediction==0).sum()));c3.metric('Botnet tahmini',int((result.prediction==1).sum()))
            view=result[['row_number','predicted_class','probability_botnet']].rename(columns={'row_number':'Satır','predicted_class':'Tahmin','probability_botnet':'Botnet model çıktısı'})
            if mode == 'Örnek kayıtlar' and st.checkbox('Örnek kayıtların gerçek etiketlerini göster', key='show_example_labels'):
                records = verified_json('app/assets/example_provenance.json', m)['records']
                labels = pd.Series([row['binary_label'] for row in records], index=range(1, len(records) + 1))
                actual = result['row_number'].map(labels)
                view.insert(1, 'Veri kümesi etiketi', actual.map({0: 'benign', 1: 'botnet'}))
                matches = int(actual.eq(result['prediction']).sum())
                st.caption(f'{len(result)} örneğin {matches} tanesinde tahmin veri kümesi etiketiyle eşleşti. '
                           'Bu sayı yalnızca seçilen örnekleri gösterir.')
            st.dataframe(view,hide_index=True,width='stretch',column_config={'Botnet model çıktısı':st.column_config.NumberColumn(format='%.6f')})
        if 'models' not in receipt:
            st.caption(f'Çıktı kaynağı: {receipt["run_id"]} · Model doğrulaması: {receipt["model_sha256"][:12]}…')
        left,right=st.columns(2)
        left.download_button('Tahmin CSV indir',result.to_csv(index=False).encode('utf-8'),'netsec_predictions.csv','text/csv',type='primary',on_click='ignore')
        right.download_button('Model ve işlem kaydı indir',json.dumps(receipt,indent=2,ensure_ascii=False).encode('utf-8'),'netsec_prediction_receipt.json','application/json',on_click='ignore')
    st.caption('Model çıktısı kalibre edilmiş güven düzeyi değildir. Her çıktı CSV’si model kimliği, dosya özeti, şema ve eşik içerir. '
               'Uygulama yüklenen CSV’yi proje klasörüne kaydetmez.')


def show_confusion_matrix(row, *, as_percentage=False):
    prediction_columns = ['Tahmin: Normal', 'Tahmin: Botnet']
    matrix = pd.DataFrame({
        'Gerçek sınıf': ['Normal', 'Botnet'],
        'Tahmin: Normal': [int(row['tn']), int(row['fn'])],
        'Tahmin: Botnet': [int(row['fp']), int(row['tp'])],
    })
    if as_percentage:
        counts = matrix[prediction_columns]
        totals = counts.sum(axis=1)
        matrix[prediction_columns] = counts.div(totals.where(totals.ne(0)), axis=0)
    colors = pd.DataFrame(
        [['background-color: #e9eff7', 'background-color: #f7e6d5'],
         ['background-color: #f7e6d5', 'background-color: #e9eff7']],
        columns=prediction_columns,
    )
    styled = matrix.style.apply(lambda _: colors, axis=None)
    if as_percentage:
        styled = styled.format('{:.4%}', subset=prediction_columns, na_rep='—')
    st.dataframe(styled, hide_index=True, width='stretch')


def controlled_device_eight(device_metrics):
    return device_metrics[(device_metrics.device_id == 8) & (device_metrics.protocol == 'E2')]


def device_eight_case(device_metrics, full_test):
    st.subheader('Cihaz 8 · Yanlış alarm karşılaştırması')
    coverage = st.radio(
        'Test kapsamı',
        ['Kontrollü LODO', 'Tüm uygun kayıtlar (keşifsel)'],
        horizontal=True,
        key='device_eight_coverage',
    )
    if coverage == 'Kontrollü LODO':
        case = controlled_device_eight(device_metrics)
    else:
        case = full_test[full_test.device_id == 8].rename(columns={
            'full_benign_n': 'benign_n',
            'full_botnet_n': 'botnet_n',
            'full_fp': 'fp',
            'full_fn': 'fn',
            'full_tn': 'tn',
            'full_tp': 'tp',
            'full_fpr': 'fpr',
        })
    models = case.set_index('model').loc[list(MODEL_LABELS)]
    first = models.iloc[0]
    st.caption(f'Test verisi · {int(first.benign_n):,} normal kayıt · {int(first.botnet_n):,} botnet kaydı')
    for column, (model, row) in zip(st.columns(2), models.iterrows()):
        with column:
            st.metric(f'{MODEL_LABELS[model]} · Yanlış alarm', int(row.fp))
            st.caption(f'Yanlış alarm oranı %{100 * row.fpr:.4f} · Kaçırılan botnet kaydı {int(row.fn):,}')
    if coverage != 'Kontrollü LODO':
        st.caption('Tam test, kontrollü test kayıtlarını da kapsar. Tahminler aynı kayıtlı modellerden gelir.')
    with st.popover('Yanlış alarm oranı nasıl hesaplandı?', icon=':material/info:', key='metric-help-fpr'):
        st.markdown('**Yanlış alarm**, normal bir kaydın botnet olarak tahmin edilmesidir. '
                    'Yanlış alarm oranı (FPR), bu hataların testteki tüm normal kayıtlara oranıdır.')
        st.markdown('**Bu kapsamdaki Random Forest örneği**')
        st.write(f'{int(first.fp):,} yanlış alarm ÷ {int(first.benign_n):,} normal kayıt = %{100 * first.fpr:.4f}.')
    visibility_key = 'device_eight_matrices_visible'
    visible = st.session_state.get(visibility_key, False)
    st.button('Matrisleri gizle' if visible else 'Matrisleri göster', key='device_eight_matrices',
              on_click=st.session_state.__setitem__, args=(visibility_key, not visible))
    if visible:
        unit = st.radio('Hücre gösterimi', ['Adet', 'Satır yüzdesi'], horizontal=True,
                        key='device_eight_matrix_unit')
        st.caption('Satırlar gerçek sınıfı, sütunlar tahmini gösterir. Turuncu hücreler sınıflandırma hatalarıdır.')
        if unit == 'Satır yüzdesi':
            st.caption('Yüzdeler, her hücredeki kayıt sayısının kendi gerçek sınıfındaki toplam kayda bölünmesiyle hesaplanır.')
        for column, (model, row) in zip(st.columns(2), models.iterrows()):
            with column:
                st.markdown(f'**{MODEL_LABELS[model]}**')
                show_confusion_matrix(row, as_percentage=unit == 'Satır yüzdesi')
        fp_gap = int(models['fp'].max() - models['fp'].min())
        if fp_gap:
            fewer_alarms = MODEL_LABELS[models['fp'].idxmin()]
            st.markdown(f'**Matris yorumu** · Bu kapsamda {fewer_alarms} **{fp_gap:,} daha az yanlış alarm** üretti.')
        else:
            st.markdown('**Matris yorumu** · Bu kapsamda iki modelin yanlış alarm sayısı eşit.')


def show_protocol_chart(by_protocol):
    metrics = {'Macro-F1': 'macro_f1', 'Yanlış alarm oranı (FPR)': 'fpr',
               'Botnet yakalama oranı': 'botnet_recall'}
    label = st.segmented_control('Grafik ölçütü', list(metrics), default='Macro-F1',
                                 required=True, key='protocol_chart_metric', wrap=True)
    metric = metrics[label]
    test_labels = ['Rastgele test (E1)', 'Cihaz ayrık test (E2)']
    values = by_protocol.loc[['E1', 'E2'], [metric, 'n']].rename(columns={metric: 'value'})
    values['test'] = test_labels

    is_rate = metric != 'macro_f1'
    value_format = '.4%' if is_rate else '.6f'
    scale = alt.Scale(zero=True) if metric == 'fpr' else alt.Scale(domain=[0, 1])
    chart = alt.Chart(values).mark_bar(size=52).encode(
        x=alt.X('test:N', title=None, sort=test_labels, axis=alt.Axis(labelAngle=0)),
        y=alt.Y('value:Q', title=label, scale=scale, axis=alt.Axis(format='.2%' if is_rate else '.2f')),
        color=alt.Color('test:N', scale=alt.Scale(domain=test_labels, range=PROTOCOL_COLORS), legend=None),
        tooltip=[alt.Tooltip('test:N', title='Test'), alt.Tooltip('value:Q', title=label, format=value_format),
                 alt.Tooltip('n:Q', title='Test kaydı', format=',d')],
    ).properties(height=230, description=f'{label} · Rastgele test ve cihaz ayrık test')
    st.altair_chart(chart, width='stretch')

    e1, e2 = values['value']
    gap = round((e2 - e1) * (100 if is_rate else 1), 4 if is_rate else 6)
    if gap:
        magnitude = f'{abs(gap):.4f} yüzde puan' if is_rate else f'{abs(gap):.6f}'
        direction = 'yüksek' if gap > 0 else 'düşük'
        comparison = f'Cihaz ayrık testte değer **{magnitude} daha {direction}**.'
    else:
        comparison = 'Gösterilen hassasiyette iki değer eşit.'
    st.markdown(f'**Grafik yorumu** · Rastgele test **{e1:{value_format}}**, cihaz ayrık test '
                f'**{e2:{value_format}}**. {comparison}')


def results():
    label('KAYITLI DENEY KANITLARI');st.title('Deney sonuçları');m=manifest()
    st.write('Görünüm kayıtlı sonuç dosyalarından okunur. Ana deneyler ve sonradan yapılan keşifsel incelemeler ayrı gösterilir.')
    device_metrics = verified_table('results/tables/device_metrics_seed42.csv', m)
    full_test = verified_table('results/tables/e2s/device_comparison.csv', m)
    device_eight_case(device_metrics, full_test)
    core,full,exploratory=st.tabs(['Ana karşılaştırma','Tam test duyarlılığı','Keşifsel özellik seçimi'])
    with core:
        summary=verified_table('results/tables/protocol_summary_seed42.csv',m)
        learned=summary[summary.model!='dummy'];chart=learned.pivot(index='model',columns='protocol',values='median_macro_f1').rename(columns={'E1':'Rastgele','E2':'Cihaz ayrık'})
        with st.container(horizontal=True, horizontal_alignment='distribute', vertical_alignment='center'):
            st.subheader('Cihaz medyanı macro-F1', width='content')
            with st.popover('Macro-F1 nasıl hesaplandı?', icon=':material/info:', key='metric-help-f1'):
                st.markdown('**F1**, kesinlik (precision) ve yakalama oranının (recall) harmonik ortalamasıdır. '
                            'Normal ve botnet sınıflarının F1 skorlarına eşit ağırlık verdik. '
                            'Grafikte her model ve protokol için 9 cihazın macro-F1 medyanı var.')
        st.bar_chart(chart,color=PROTOCOL_COLORS,y_label='Macro-F1',stack=False)
        st.caption('Her protokol 9 fiziksel cihazla özetlenir. Skorlar tavana yakındır; küçük sıralama farkları büyük üstünlük değildir.')
        scores = device_metrics[device_metrics.model != 'dummy'].pivot(
            index=['model', 'device_id'], columns='protocol', values='macro_f1'
        )
        drops = scores['E1'] - scores['E2']
        worst_model, worst_device = drops.idxmax()
        worst_model_name = MODEL_LABELS.get(worst_model, worst_model.upper())
        drop_text = f'{drops.max():.6f}'.replace('.', ',')
        st.markdown(
            f'Öğrenen modellerde en büyük macro-F1 düşüşü (E1 − E2) **{drop_text}** '
            f'({worst_model_name}, Cihaz {worst_device}). Önceden belirlenen pratik önem eşiği **0,10**.'
        )
        display=summary.copy();display['median_fpr']*=100
        st.dataframe(display.rename(columns={'model':'Model','protocol':'Protokol','median_macro_f1':'Medyan F1','min_macro_f1':'En düşük F1',
                                            'median_fpr':'Medyan FPR (%)','median_botnet_recall':'Medyan saldırı yakalama'})[
                     ['Model','Protokol','Medyan F1','En düşük F1','Medyan FPR (%)','Medyan saldırı yakalama']],hide_index=True,width='stretch',
                     column_config={col:st.column_config.NumberColumn(format='%.6f') for col in ['Medyan F1','En düşük F1','Medyan FPR (%)','Medyan saldırı yakalama']})
        c1,c2=st.columns(2);model=c1.selectbox('Cihaz sonuçları için model',['rf','xgb','dt','lr','dummy'],format_func=lambda n:MODEL_LABELS.get(n,n.upper()))
        device=c2.selectbox('İncelenecek cihaz',list(range(1,10)),index=7,format_func=lambda n:f'{n} · {m["devices"][str(n)]}')
        per = device_metrics[(device_metrics.model == model) & (device_metrics.device_id == device)]
        by_protocol = per.set_index('protocol')
        e1, e2 = by_protocol.loc['E1'], by_protocol.loc['E2']
        gap = e2.macro_f1 - e1.macro_f1
        gap_display = f'{gap:+.6f}' if round(gap, 6) else '0.000000'
        st.markdown(f'**Seçimin özeti** · Cihaz ayrık testte macro-F1 **{e2.macro_f1:.6f}** '
                    f'(rastgele teste göre **{gap_display}**). Yanlış alarm oranı '
                    f'rastgele testte **%{100 * e1.fpr:.4f}**, cihaz ayrık testte **%{100 * e2.fpr:.4f}**.')
        if st.toggle('Karşılaştırma grafiğini göster', key='show_protocol_chart'):
            show_protocol_chart(by_protocol)
        st.dataframe(per[['protocol', 'macro_f1', 'fpr', 'botnet_recall', 'tn', 'fp', 'fn', 'tp']],
                     hide_index=True, width='stretch')
        st.caption('Bu ayrıntı tablosunda oranlar 0–1 aralığındadır. FP: yanlış alarm; FN: kaçırılan saldırı.')
        with st.expander('Seçilen cihaz ve modelin karışıklık matrisleri'):
            for column, (protocol, caption) in zip(st.columns(2), [('E1', 'Rastgele test'), ('E2', 'Cihaz ayrık test')]):
                with column:
                    st.markdown(f'**{caption} ({protocol})**')
                    show_confusion_matrix(by_protocol.loc[protocol])
            st.caption('Her matris kendi test kapsamındaki kayıtları sayar. Rastgele test, cihaz başına daha az kayıt içerir.')
        st.subheader('Cihazlara göre macro-F1 farkı ve güven aralıkları')
        st.caption('E1 rastgele bölmeyi, E2 ise cihazı eğitim dışında bırakan LODO testini gösterir.')
        heatmap, intervals = st.columns(2)
        rel = 'results/figures/paired_gap_heatmap_seed42.png'
        heatmap.image(str(checked_path(rel, m['inputs'][rel])),
                      caption='Cihaz bazında E1 − E2 farkı. Pozitif değer rastgele test skorunun daha yüksek olduğunu gösterir.',
                      width='stretch')
        rel = 'results/figures/median_gap_ci_seed42.png'
        intervals.image(str(checked_path(rel, m['inputs'][rel])),
                        caption='Dokuz eşlenmiş cihazın medyan farkı ve %95 bootstrap aralığı. Eşdeğerliği değerlendirmek ayrı bir test gerektirir.',
                        width='stretch')
        with intervals.popover('Güven aralığı nasıl hesaplandı?', icon=':material/info:', key='metric-help-ci'):
            rf_stats = verified_json('results/tables/paired_statistics_seed42.json', m)['rf']
            low, high = rf_stats['ci95_percentile']
            trials = f"{rf_stats['bootstrap_resamples']:,}".replace(',', '.')
            st.markdown(
                '**Ne gösterir?** Medyan E1 − E2 farkının örnekleme belirsizliğini.\n\n'
                '1. Her cihaz için E1 ve E2 macro-F1 skorlarının farkını aldık.\n'
                f'2. Bu dokuz farktan geri koyarak dokuz değer çektik ve medyanı hesapladık. '
                f'İşlemi {trials} kez tekrarladık (tohum {rf_stats["bootstrap_seed"]}).\n'
                '3. Medyanların %2,5 ve %97,5 yüzdelik dilimlerini aralığın sınırları olarak aldık.'
            )
            st.caption(f'Random Forest için alt sınır {low:.6f}, üst sınır {high:.6f}. '
                       'Aralığın sıfırı içermesi, etkinin yönü konusunda belirsizlik olduğunu gösterir.')
        with st.expander('Tekrarlı eğitim sonuçları'):
            repeats = verified_table('results/tables/selected_model_seed_summary.csv', m)
            columns = {
                'model': 'Model',
                'seed': 'Eğitim tohumu',
                'lodo_median_macro_f1': 'Medyan LODO macro-F1',
                'lodo_worst_device_macro_f1': 'En düşük LODO macro-F1',
                'median_paired_gap': 'Medyan E1 − E2 farkı',
            }
            table = repeats[list(columns)].rename(columns=columns)
            table['Model'] = table['Model'].map(MODEL_LABELS)
            st.dataframe(table, hide_index=True, width='stretch', column_config={
                column: st.column_config.NumberColumn(format='%.6f') for column in list(columns.values())[2:]
            })
            st.caption('42, 52 ve 62 eğitim tohumlarında cihazlar ve veri bölmeleri sabit tutuldu.')
        st.download_button('Ana özet tablosunu indir',summary.to_csv(index=False).encode(),'protocol_summary_seed42.csv','text/csv',on_click='ignore')
    with full:
        st.subheader('Modeller aynı; test kapsamı daha geniş')
        st.write('45 kayıtlı değerlendirme, model başına toplam 6.904.827 uygun kaydı kapsar. Eğitimli modeller değişmez; yeni eğitim yapılmaz. '
                 'Tam testler kontrollü test kayıtlarını içerir, bağımsız yeni bir veri kümesi değildir.')
        fullsummary=verified_table('results/tables/e2s/model_summary.csv',m);st.dataframe(fullsummary,hide_index=True,width='stretch')
        rel = 'results/figures/e2s/false_positive_rates.png'
        st.image(str(checked_path(rel, m['inputs'][rel])),
                 caption='RF ve XGBoost için cihaz bazında kontrollü ve tam test yanlış alarm oranları.',
                 width='stretch')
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
