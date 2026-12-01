"""Exercise actual Streamlit pages, file uploads, downloads and stale-output clearing."""
import pytest
streamlit=pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest
from src.netsec.demonstrator import ROOT,manifest,example_bytes,verified_table,device_table
import pandas as pd


def app():
    return AppTest.from_file(str(ROOT/'app/streamlit_app.py'),default_timeout=30).run()


def result_missing(at):
    try:
        at.session_state['prediction_result']
        return False
    except KeyError:
        return True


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
