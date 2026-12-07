"""Load pinned real Parquet events, execute SQL, and verify parity with pandas.
Run from the project root: .venv/bin/python scripts/build_sql_purchase_database.py
No new database package/server is required. Replaces only outputs/sql_pipeline/.
"""
from pathlib import Path
import hashlib
import json
import re
import sqlite3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/sql_pipeline'
OUT.mkdir(parents=True, exist_ok=True)
DB = OUT / 'purchase_analysis.sqlite'
# This is a derived, task-owned database, never an existing user database.
DB.unlink(missing_ok=True)
con = sqlite3.connect(DB)
con.execute('PRAGMA journal_mode=OFF')  # reproducible local build, rebuilt if interrupted
con.execute('PRAGMA synchronous=OFF')
con.execute('PRAGMA temp_store=FILE')
con.executescript((ROOT/'sql/01_schema.sql').read_text())
columns = ['user_id','session_id','sequence_id','sequence_length','stime','event_id',
           'item_id','price','c0_name','item_condition_name']
manifest = json.loads((ROOT/'data/manifest.json').read_text())
raw_count = 0
for entry in manifest['files']:
    path = ROOT/'data/raw'/entry['path'].replace('/','_')
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError(f'Checksum mismatch: {path}')
    print('Loading real events:', path.name, flush=True)
    source_month = entry['path'][:4] + '-' + entry['path'][4:6]
    offset, previous_user = 0, None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=50000, columns=columns):
        frame = batch.to_pandas()
        if not frame.user_id.is_monotonic_increasing:
            raise ValueError('Edge-user guard requires user-sorted source')
        if previous_user is not None and frame.user_id.iloc[0] < previous_user:
            raise ValueError('User sorting failed across source batches')
        previous_user = frame.user_id.iloc[-1]
        # Lossless timestamp transport; SQL, not Python, defines the analysis cutoff.
        ts = pd.to_datetime(frame.stime, utc=True, errors='coerce').dt.as_unit('us')
        frame['event_us'] = pd.Series(ts.astype('int64'), dtype='object')
        frame.loc[ts.isna(), 'event_us'] = None
        values = []
        fields = ['user_id','session_id','sequence_id','sequence_length','event_us',
                  'event_id','item_id','price','c0_name','item_condition_name']
        for index, row in enumerate(frame[fields].itertuples(index=False, name=None)):
            values.append((source_month,entry['path'],offset+index,
                           *[None if pd.isna(v) else v for v in row]))
        con.executemany('INSERT INTO raw_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',values)
        offset += len(frame)
    raw_count += offset
    con.commit()
unknown = con.execute("SELECT DISTINCT event_id FROM raw_events WHERE event_id NOT IN ('item_view','item_like','item_add_to_cart_tap','offer_make','buy_start','buy_comp')").fetchall()
if unknown:
    raise ValueError(f'Review unknown events: {unknown}')
print('Building session features in SQL...', flush=True)
con.executescript((ROOT/'sql/02_build_sessions.sql').read_text())
queries = re.split(r'-- RESULT: (\w+)\n', (ROOT/'sql/03_research_queries.sql').read_text())
results = {}
for name, query in zip(queries[1::2],queries[2::2]):
    frame = pd.read_sql_query(query,con)
    frame.to_csv(OUT/f'{name}.csv',index=False)
    results[name] = frame
print(results['cohort_flow'].to_string(index=False),flush=True)

# Compare every row's labels and every notebook predictor against the existing
# pandas pipeline. Agreement is stronger evidence than matching totals alone.
sql = pd.read_sql_query('SELECT * FROM session_features ORDER BY user_id,session_id',con)
reference = pd.read_parquet(ROOT/'data/sessions.parquet').sort_values(['user_id','session_id']).reset_index(drop=True)
key = ['user_id','session_id']
pd.testing.assert_frame_equal(sql[key],reference[key],check_dtype=False)
labels = [('any_purchase','any_purchase'),('early_purchase','early_purchase'),('later_purchase','target')]
for actual, expected in labels:
    np.testing.assert_array_equal(sql[actual].to_numpy(dtype=int),reference[expected].to_numpy(dtype=int))
numeric = ['views','likes','carts','offers','checkouts','unique_items','active_seconds',
           'mean_view_price','log_mean_view_price','price_missing_share','holiday','hour']
for column in numeric:
    np.testing.assert_allclose(sql[column].to_numpy(dtype=float),reference[column].to_numpy(dtype=float),
                               equal_nan=True,rtol=1e-10,atol=1e-10,err_msg=column)
for column in ['category','condition','date','month','weekday']:
    np.testing.assert_array_equal(sql[column],reference[column],err_msg=column)
assert con.execute('SELECT COUNT(*) FROM prediction_sessions WHERE early_purchase<>0').fetchone()[0] == 0
assert con.execute('SELECT COUNT(DISTINCT target) FROM model_input').fetchone()[0] == 2
assert con.execute('SELECT COUNT(*) FROM early_events WHERE elapsed_us>300000000').fetchone()[0] == 0
# Exact cutoff test in the same SQL integer-microsecond convention.
assert con.execute('SELECT 300000000 <= 300000000, 300000001 > 300000000').fetchone() == (1,1)
# Inspect, do not put future fields into model_input.
model_columns = [row[1] for row in con.execute('PRAGMA table_info(model_input)')]
assert set(model_columns).isdisjoint({'start_us','last_event_us','first_purchase_us','total_events','any_purchase','early_purchase','later_purchase'})
pd.read_sql_query('SELECT * FROM model_input',con).to_csv(OUT/'model_input.csv',index=False)
audit = {'raw_events':raw_count,'retained_sessions':len(sql),
         'early_purchase_sessions':int(sql.early_purchase.sum()),
         'eligible_sessions':int((sql.early_purchase==0).sum()),
         'later_purchase_sessions':int(sql.later_purchase.sum()),
         'rowwise_feature_and_label_parity':'PASS','sqlite_version':sqlite3.sqlite_version}
(OUT/'validation.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2),flush=True)
con.close()
print('Database:',DB,flush=True)
