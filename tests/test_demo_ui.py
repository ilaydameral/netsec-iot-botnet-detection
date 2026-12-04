"""Exercise actual Streamlit pages, file uploads, downloads and stale-output clearing."""
import json
from hashlib import sha256

import pytest
streamlit=pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest
from src.netsec.demonstrator import (ROOT,manifest,example_bytes,verified_table,verified_json,device_table,
                                    parse_csv,predict_frame)
import pandas as pd
import pyarrow as pa


def app():
    return AppTest.from_file(str(ROOT/'app/streamlit_app.py'),default_timeout=30).run()


def result_missing(at):
    try:
        at.session_state['prediction_result']
        return False
    except KeyError:
        return True


def check_matrix(frame, row, prefix=''):
    assert frame['Gerçek sınıf'].tolist() == ['Normal', 'Botnet']
    assert frame['Tahmin: Normal'].tolist() == [row[f'{prefix}tn'], row[f'{prefix}fn']]
    assert frame['Tahmin: Botnet'].tolist() == [row[f'{prefix}fp'], row[f'{prefix}tp']]


def test_all_five_pages_load_and_example_prediction_has_downloads():
    at=app();assert not at.exception
    for path in ['pages/data.py','pages/results.py','pages/model_card.py','pages/detect.py']:
        at.switch_page(path).run();assert not at.exception,path
    button=next(b for b in at.button if b.label=='Tahminleri üret');button.click().run();assert not at.exception
    values=[m.value for m in at.metric][-3:]
    assert values[0]=='32' and int(values[1])+int(values[2])==32
    assert any(d.label=='Tahmin CSV indir' for d in at.get('download_button'))
    at.selectbox(key='prediction_model').set_value('xgb').run()
    assert result_missing(at)


def test_uploaded_valid_and_invalid_csv_flow_resets_previous_results():
    at=app().switch_page('pages/detect.py').run();at.radio(key='input_mode').set_value('CSV yükle').run()
    raw=example_bytes(manifest());at.file_uploader[0].upload('example.csv',raw,'text/csv').run()
    assert not at.exception and any('Şema doğrulandı' in s.value for s in at.success)
    next(b for b in at.button if b.label=='Tahminleri üret').click().run();assert not at.exception
    assert len(at.session_state['prediction_result'])==32
    at.file_uploader[0].upload('bad.csv',b'wrong,label\n1,0\n','text/csv').run()
    assert not at.exception and at.error
    assert result_missing(at)
    assert next(b for b in at.button if b.label=='Tahminleri üret').disabled


def test_example_labels_are_aligned_for_both_models_and_hidden_for_uploads():
    at = app().switch_page('pages/detect.py').run()
    records = verified_json('app/assets/example_provenance.json')['records']
    expected = [{0: 'benign', 1: 'botnet'}[row['binary_label']] for row in records]
    for model in ['rf', 'xgb']:
        at.selectbox(key='prediction_model').set_value(model).run()
        next(b for b in at.button if b.label == 'Tahminleri üret').click().run()
        at.checkbox(key='show_example_labels').check().run()
        assert not at.exception
        table = next(d.value for d in at.dataframe if 'Veri kümesi etiketi' in d.value)
        assert table['Satır'].tolist() == list(range(1, len(expected) + 1))
        assert table['Veri kümesi etiketi'].tolist() == expected
        matches = int(table['Veri kümesi etiketi'].eq(table['Tahmin']).sum())
        assert any(f'{matches} tanesinde tahmin' in c.value for c in at.caption)
        assert 'Veri kümesi etiketi' not in at.session_state['prediction_result']
    at.radio(key='input_mode').set_value('CSV yükle').run()
    at.file_uploader[0].upload('same-bytes.csv', example_bytes(), 'text/csv').run()
    next(b for b in at.button if b.label == 'Tahminleri üret').click().run()
    assert not at.exception
    assert not at.checkbox
    assert all('Veri kümesi etiketi' not in d.value for d in at.dataframe)


def test_single_example_prediction_uses_only_the_selected_record():
    at = app().switch_page('pages/detect.py').run()
    at.radio(key='input_mode').set_value('Tek kayıt deneyi').run()
    m = manifest()
    sample = example_bytes(m)
    parsed = parse_csv(sample, m['schema']['features'])
    lines = sample.splitlines(keepends=True)

    for model, number, actual_class, comparison in [('rf', 1, 'Normal', '<'), ('xgb', 17, 'Botnet', '≥')]:
        at.selectbox(key='prediction_model').set_value(model)
        at.selectbox(key='single_example_row').set_value(number).run()
        assert result_missing(at)
        next(b for b in at.button if b.label == 'Tahmini çalıştır').click().run()
        assert not at.exception
        result = at.session_state['prediction_result']
        receipt = at.session_state['prediction_receipt']
        expected, _ = predict_frame(parsed.frame, model, m)
        assert len(result) == 1
        assert result.iloc[0]['probability_botnet'] == pytest.approx(expected.iloc[number - 1]['probability_botnet'])
        assert receipt['example_row_number'] == number
        assert receipt['input_sha256'] == sha256(lines[0] + lines[number]).hexdigest()
        assert {metric.label: metric.value for metric in at.metric}['Modelin tahmini'] == actual_class
        decision = next(e for e in at.expander if e.label == 'Karar nasıl oluştu?')
        assert f'{comparison} 0,5 → {actual_class}' in decision.markdown[0].value
        assert not any('Gerçek etiket' in notice.value for notice in at.success)
        at.toggle(key='show_single_example_label').set_value(True).run()
        assert any(f'Gerçek etiket **{actual_class}**' in notice.value for notice in at.success)

    at.selectbox(key='single_example_row').set_value(1).run()
    assert result_missing(at) and not at.toggle
    at.radio(key='input_mode').set_value('CSV yükle').run()
    assert all(widget.key != 'single_example_row' for widget in at.selectbox)


def test_same_record_comparison_matches_both_saved_predictions():
    at = app().switch_page('pages/detect.py').run()
    at.radio(key='input_mode').set_value('Tek kayıt deneyi').run()
    at.selectbox(key='single_example_row').set_value('disagreement').run()
    assert result_missing(at)
    next(b for b in at.button if b.label == 'İki modeli karşılaştır').click().run()
    assert not at.exception
    result = at.session_state['prediction_result'].set_index('model')
    receipt = at.session_state['prediction_receipt']
    provenance = verified_json('app/assets/comparison_example_provenance.json')
    raw = (ROOT / receipt['example_asset']).read_bytes()
    row_id = provenance['record']['row_id']
    for model, expected_label in [('rf', 0), ('xgb', 1)]:
        run = verified_json(manifest()['models'][model]['metadata'])
        archived = pd.read_parquet(ROOT / run['predictions']).set_index('row_id').loc[row_id]
        assert archived['binary_label'] == provenance['record']['binary_label'] == 1
        assert result.at[model, 'prediction'] == archived['prediction'] == expected_label
        assert result.at[model, 'probability_botnet'] == pytest.approx(archived['probability_botnet'], abs=1e-12)
        assert receipt['models'][model]['input_sha256'] == sha256(raw).hexdigest() == receipt['input_sha256']
    assert [metric.value for metric in at.metric] == ['Normal', 'Botnet']
    assert not any('Gerçek etiket ·' in item.value for item in at.markdown)
    at.toggle(key='show_comparison_label').set_value(True).run()
    assert any('Gerçek etiket · Botnet' in item.value for item in at.markdown)
    assert any('botnet kaydını kaçırdı' in item.value for item in at.warning)
    assert any('gerçek etiketle eşleşti' in item.value for item in at.success)
    at.selectbox(key='single_example_row').set_value(1).run()
    assert result_missing(at)


def test_device_eight_case_matches_each_saved_test_population():
    at = app().switch_page('pages/results.py').run()
    primary = verified_table('results/tables/device_metrics_seed42.csv')
    full = verified_table('results/tables/e2s/device_comparison.csv')

    def case_matrices():
        return [frame.value for frame in at.dataframe if 'Gerçek sınıf' in frame.value][:-2]

    assert not case_matrices()
    at.button(key='device_eight_matrices').click().run()
    assert at.button(key='device_eight_matrices').label == 'Matrisleri gizle'
    for label, source, prefix in [
        ('Kontrollü LODO', primary[primary.protocol == 'E2'], ''),
        ('Tüm uygun kayıtlar (keşifsel)', full, 'full_'),
    ]:
        at.radio(key='device_eight_coverage').set_value(label).run()
        assert not at.exception
        at.radio(key='device_eight_matrix_unit').set_value('Adet').run()
        counts = {metric.label: metric.value for metric in at.metric}
        captions = [caption.value for caption in at.caption]
        rows = source[source.device_id == 8].set_index('model').loc[['rf', 'xgb']]
        for name, (_, row), matrix in zip(['Random Forest', 'XGBoost'], rows.iterrows(), case_matrices(), strict=True):
            assert counts[f'{name} · Yanlış alarm'] == str(int(row[f'{prefix}fp']))
            assert f'Yanlış alarm oranı %{100 * row[f"{prefix}fpr"]:.4f} · Kaçırılan botnet kaydı {int(row[f"{prefix}fn"]):,}' in captions
            assert f'Test verisi · {int(row[f"{prefix}benign_n"]):,} normal kayıt · {int(row[f"{prefix}botnet_n"]):,} botnet kaydı' in captions
            check_matrix(matrix, row, prefix)
        gap = int(rows.loc['rf', f'{prefix}fp'] - rows.loc['xgb', f'{prefix}fp'])
        assert any(f'XGBoost **{gap:,} daha az yanlış alarm**' in item.value for item in at.markdown)
        at.radio(key='device_eight_matrix_unit').set_value('Satır yüzdesi').run()
        assert not at.exception
        for (_, row), matrix in zip(rows.iterrows(), case_matrices(), strict=True):
            assert matrix['Gerçek sınıf'].tolist() == ['Normal', 'Botnet']
            benign_n = row[f'{prefix}benign_n']
            botnet_n = row[f'{prefix}botnet_n']
            assert matrix['Tahmin: Normal'].tolist() == pytest.approx([row[f'{prefix}tn'] / benign_n, row[f'{prefix}fn'] / botnet_n])
            assert matrix['Tahmin: Botnet'].tolist() == pytest.approx([row[f'{prefix}fp'] / benign_n, row[f'{prefix}tp'] / botnet_n])
    at.button(key='device_eight_matrices').click().run()
    assert not at.exception and not case_matrices()


def test_result_model_and_device_controls_match_all_45_saved_comparisons():
    at=app().switch_page('pages/results.py').run()
    saved=verified_table('results/tables/device_metrics_seed42.csv')
    columns=['protocol','macro_f1','fpr','botnet_recall','tn','fp','fn','tp']
    for model in ['rf','xgb','dt','lr','dummy']:
        at.selectbox[0].set_value(model).run()
        for device in range(1,10):
            at.selectbox[1].set_value(device).run();assert not at.exception
            shown=next(d.value for d in at.dataframe if list(d.value.columns)==columns)
            expected=saved[(saved.model==model)&(saved.device_id==device)][columns]
            pd.testing.assert_frame_equal(shown.reset_index(drop=True),expected.reset_index(drop=True))
            by_protocol = expected.set_index('protocol')
            e1, e2 = by_protocol.loc['E1'], by_protocol.loc['E2']
            insight = next(item.value for item in at.markdown if item.value.startswith('**Seçimin özeti**'))
            gap = round(e2.macro_f1 - e1.macro_f1, 6)
            expected_gap = f'{gap:+.6f}' if gap else '0.000000'
            assert f'**{e2.macro_f1:.6f}** (rastgele teste göre **{expected_gap}**)' in insight
            assert f'rastgele testte **%{100 * e1.fpr:.4f}**, cihaz ayrık testte **%{100 * e2.fpr:.4f}**' in insight
            matrices = next(p for p in at.expander if p.label == 'Seçilen cihaz ve modelin karışıklık matrisleri').dataframe
            for protocol, matrix in zip(['E1', 'E2'], matrices, strict=True):
                check_matrix(matrix.value, by_protocol.loc[protocol])


def test_archived_figures_and_repeated_runs_are_displayed():
    at = app().switch_page('pages/results.py').run()
    assert not at.exception
    images = [item for node in at.get('image') for item in node.proto.imgs]
    assert len(images) == 3 and all(item.url for item in images)
    assert any('E1 − E2' in item.caption for item in images)
    assert any('bootstrap' in item.caption for item in images)
    assert any('tam test yanlış alarm' in item.caption for item in images)
    repeats = verified_table('results/tables/selected_model_seed_summary.csv')
    shown = next(p for p in at.expander if p.label == 'Tekrarlı eğitim sonuçları').dataframe[0].value
    assert shown['Model'].tolist() == repeats['model'].map({'rf': 'Random Forest', 'xgb': 'XGBoost'}).tolist()
    assert shown['Eğitim tohumu'].tolist() == repeats['seed'].tolist()
    assert shown['Medyan LODO macro-F1'].tolist() == repeats['lodo_median_macro_f1'].tolist()
    assert shown['En düşük LODO macro-F1'].tolist() == repeats['lodo_worst_device_macro_f1'].tolist()
    assert shown['Medyan E1 − E2 farkı'].tolist() == repeats['median_paired_gap'].tolist()


def test_largest_macro_f1_drop_matches_the_paper_and_saved_device_results():
    at = app().switch_page('pages/results.py').run()
    saved = verified_table('results/tables/device_metrics_seed42.csv')
    scores = saved[(saved.model == 'lr') & (saved.device_id == 4)].set_index('protocol').macro_f1
    drop = f"{scores['E1'] - scores['E2']:.6f}".replace('.', ',')
    assert drop == '0,009701'
    assert any(f'**{drop}** (LR, Cihaz 4). Önceden belirlenen pratik önem eşiği **0,10**.' in item.value
               for item in at.markdown)


def test_protocol_chart_follows_metric_model_and_device():
    at = app().switch_page('pages/results.py').run()
    saved = verified_table('results/tables/device_metrics_seed42.csv')
    toggle = at.toggle(key='show_protocol_chart')
    assert all(widget.key != 'protocol_chart_metric' for widget in at.segmented_control)
    toggle.set_value(True).run()
    for model, device, label, field, value_format in [
        ('rf', 8, 'Macro-F1', 'macro_f1', '.6f'),
        ('rf', 8, 'Yanlış alarm oranı (FPR)', 'fpr', '.4%'),
        ('xgb', 8, 'Yanlış alarm oranı (FPR)', 'fpr', '.4%'),
        ('xgb', 1, 'Yanlış alarm oranı (FPR)', 'fpr', '.4%'),
        ('dummy', 1, 'Botnet yakalama oranı', 'botnet_recall', '.4%'),
    ]:
        at.selectbox[0].set_value(model)
        at.selectbox[1].set_value(device)
        at.segmented_control(key='protocol_chart_metric').set_value(label).run()
        assert not at.exception
        desc = f'{label} · Rastgele test ve cihaz ayrık test'
        chart = next(node.proto for node in at.get('vega_lite_chart')
                     if json.loads(node.proto.spec).get('description') == desc)
        plotted = pa.ipc.open_stream(chart.datasets[0].data.data).read_pandas()
        rows = saved[(saved.model == model) & (saved.device_id == device)].set_index('protocol').loc[['E1', 'E2']]
        assert plotted['test'].tolist() == ['Rastgele test (E1)', 'Cihaz ayrık test (E2)']
        assert plotted['value'].tolist() == rows[field].tolist()
        assert plotted['n'].tolist() == rows['n'].tolist()
        e1, e2 = rows[field]
        comment = next(item.value for item in at.markdown if item.value.startswith('**Grafik yorumu**'))
        assert f'Rastgele test **{e1:{value_format}}**, cihaz ayrık test **{e2:{value_format}}**' in comment
        if e1 == e2:
            assert 'iki değer eşit' in comment
        else:
            assert ('daha yüksek' if e2 > e1 else 'daha düşük') in comment
    at.toggle(key='show_protocol_chart').set_value(False).run()
    assert all(widget.key != 'protocol_chart_metric' for widget in at.segmented_control)
    assert not any(item.value.startswith('**Grafik yorumu**') for item in at.markdown)


def test_metric_explanations_match_the_saved_scope_and_bootstrap_method():
    at = app().switch_page('pages/results.py').run()
    assert not at.exception and len(at.get('popover')) == 3
    rf_stats = verified_json('results/tables/paired_statistics_seed42.json')['rf']
    draws = f"{rf_stats['bootstrap_resamples']:,}".replace(',', '.')
    assert any(f'{draws} kez tekrarladık (tohum {rf_stats["bootstrap_seed"]})' in node.value for node in at.markdown)
    low, high = rf_stats['ci95_percentile']
    assert any(f'alt sınır {low:.6f}, üst sınır {high:.6f}' in node.value for node in at.caption)
    assert any('474 yanlış alarm ÷ 30,000 normal kayıt = %1.5800' in node.value for node in at.markdown)
    at.radio(key='device_eight_coverage').set_value('Tüm uygun kayıtlar (keşifsel)').run()
    assert not at.exception
    assert any('697 yanlış alarm ÷ 42,784 normal kayıt = %1.6291' in node.value for node in at.markdown)
    assert all('474 yanlış alarm ÷' not in node.value for node in at.markdown)


def test_data_controls_match_all_nine_device_counts():
    at=app().switch_page('pages/data.py').run();saved=device_table()
    for device in range(1,10):
        at.selectbox[0].set_value(device).run();assert not at.exception
        row=saved[saved.device_id==device].iloc[0]
        assert [int(m.value.replace(',','')) for m in at.metric][-3:]==[row.benign,row.botnet,row.eligible_rows]


def test_upload_removal_navigation_and_independent_sessions_clear_or_isolate_results():
    at=app().switch_page('pages/detect.py').run();at.radio(key='input_mode').set_value('CSV yükle').run()
    at.file_uploader[0].upload('example.csv',example_bytes(),'text/csv').run()
    next(b for b in at.button if b.label=='Tahminleri üret').click().run()
    other=app().switch_page('pages/detect.py').run();assert result_missing(other)
    at.file_uploader[0].set_value(None).run();assert not at.exception
    assert result_missing(at) and next(b for b in at.button if b.label=='Tahminleri üret').disabled
    at.switch_page('pages/results.py').run();at.switch_page('pages/detect.py').run()
    assert not at.exception and result_missing(at)
