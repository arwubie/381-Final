"""Reconstruct session features from the three original MerRec shards."""
from pathlib import Path
import hashlib
import json
import random
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KEY = ['user_id', 'session_id']
EVENTS = {'item_view': 'views', 'item_like': 'likes',
          'item_add_to_cart_tap': 'carts', 'offer_make': 'offers',
          'buy_start': 'checkouts', 'buy_comp': 'purchases'}
COLUMNS = KEY + ['sequence_id', 'sequence_length', 'stime', 'event_id',
                 'item_id', 'price', 'c0_name', 'item_condition_name']


def mode_by_session(frame, column):
    counts = frame.groupby(KEY + [column]).size().rename('count').reset_index()
    counts = counts.sort_values(KEY + ['count', column], ascending=[True, True, False, True])
    return counts.drop_duplicates(KEY).set_index(KEY)[column]


def make_sessions(events):
    """Features use t <= start+300s; target uses t > start+300s."""
    e = events.sort_values(KEY + ['stime', 'event_id', 'item_id']).copy()
    g = e.groupby(KEY, sort=False)
    e['elapsed'] = (e.stime - g.stime.transform('min')).dt.total_seconds()
    s = g.agg(start=('stime', 'min'), end=('stime', 'max'),
              total_events=('event_id', 'size'))
    for event, name in EVENTS.items():
        times = e[e.event_id.eq(event)].groupby(KEY).stime.min()
        s['first_' + name] = times
    s['any_purchase'] = s.first_purchases.notna().astype(int)
    early = e[e.elapsed.le(300)].copy()
    eg = early.groupby(KEY, sort=False)
    features = eg.agg(early_events=('event_id', 'size'),
                      unique_items=('item_id', 'nunique'),
                      active_seconds=('elapsed', 'max'))
    counts = pd.crosstab([early.user_id, early.session_id], early.event_id)
    for event, name in EVENTS.items():
        features[name] = counts.get(event, pd.Series(0, index=counts.index))
    viewed = early[early.event_id.eq('item_view')]
    features['mean_view_price'] = viewed.groupby(KEY).price.mean()
    early['missing_price'] = early.price.isna().astype(float)
    features['price_missing_share'] = early.groupby(KEY).missing_price.mean()
    # Modes refer to viewed items, falling back to all early interactions.
    # Sorting makes ties reproducible; missing categories stay explicit.
    for source, target in [('c0_name', 'category'), ('item_condition_name', 'condition')]:
        fallback = mode_by_session(early, source)
        modes = mode_by_session(viewed, source)
        features[target] = modes.reindex(features.index).fillna(fallback)
    s = s.join(features)
    s['early_purchase'] = s.purchases.gt(0)
    s['target'] = (s.first_purchases.notna() &
                   ((s.first_purchases - s.start).dt.total_seconds() > 300)).astype(int)
    s['date'] = s.start.dt.strftime('%Y-%m-%d')
    s['month'] = s.start.dt.strftime('%Y-%m')
    s['weekday'] = s.start.dt.day_name()
    s['hour'] = s.start.dt.hour
    s['holiday'] = s.date.isin(['2023-07-04', '2023-09-04']).astype(int)
    s['holiday_window'] = s.date.between('2023-07-01', '2023-07-04') | s.date.between('2023-09-02', '2023-09-04')
    s['log_mean_view_price'] = np.log1p(s.mean_view_price)
    s['duration_minutes'] = (s.end - s.start).dt.total_seconds() / 60
    return s.reset_index()


def prepare():
    (ROOT / 'outputs').mkdir(parents=True, exist_ok=True)
    sessions, audit, manifest = [], [], []
    metadata = json.loads((ROOT / 'data/dataset_metadata.json').read_text())
    rng = random.Random(42)
    for month in ['20230701', '20230801', '20230901']:
        paths = sorted(r['rfilename'] for r in metadata['siblings'] if r['rfilename'].startswith(month + '/'))
        relative = rng.choice(paths)
        p = ROOT / 'data/raw' / relative.replace('/', '_')
        if not p.exists():
            raise FileNotFoundError(f'{p}: run scripts/download_data.py first')
        print('Reading', p.name, flush=True)
        e = pd.read_parquet(p, columns=COLUMNS)
        record = {'month': month, 'raw_rows': len(e), 'raw_users': e.user_id.nunique(),
                  'raw_sessions': e.groupby(KEY).ngroups,
                  'user_order_monotonic': bool(e.user_id.is_monotonic_increasing)}
        # File edges may cut a user history. Remove both edge users regardless
        # of sequence completeness, then reject any incomplete sequence's user.
        edge_users = {e.user_id.iloc[0], e.user_id.iloc[-1]}
        seq = e.groupby(['user_id', 'sequence_id']).agg(n=('stime', 'size'), expected=('sequence_length', 'first'))
        bad_users = set(seq[seq.n.ne(seq.expected)].index.get_level_values('user_id'))
        record['incomplete_sequence_users'] = len(bad_users)
        if not record['user_order_monotonic']:
            raise ValueError('Shard not sorted by user; edge-user exclusion requires review.')
        e = e[~e.user_id.isin(edge_users | bad_users)].copy()
        record['rows_after_boundary_user_filter'] = len(e)
        e['stime'] = pd.to_datetime(e.stime, utc=True, errors='coerce')
        e = e.dropna(subset=KEY + ['stime', 'event_id', 'item_id'])
        if not set(e.event_id).issubset(EVENTS):
            raise ValueError('Unknown event labels')
        # The source has no event UUID: remove exact duplicate selected records.
        n = len(e)
        e = e.drop_duplicates(COLUMNS)
        record['duplicate_rows_removed'] = n - len(e)
        e['price'] = pd.to_numeric(e.price, errors='coerce')
        invalid = e.price.le(0) | ~np.isfinite(e.price)
        record['invalid_or_missing_prices'] = int(invalid.sum())
        e.loc[invalid, 'price'] = np.nan
        for c in ['c0_name', 'item_condition_name']:
            record[c + '_missing'] = int(e[c].isna().sum())
            e[c] = e[c].fillna('Unknown').replace('', 'Unknown')
        s = make_sessions(e)
        # Conservative 24-hour guards at both monthly observation boundaries.
        begin = pd.Timestamp(month, tz='UTC')
        finish = begin + pd.offsets.MonthBegin(1)
        keep = s.start.ge(begin + pd.Timedelta(days=1)) & s.end.lt(finish - pd.Timedelta(days=1))
        record['month_boundary_sessions_removed'] = int((~keep).sum())
        s = s[keep].copy()
        record['retained_sessions'] = len(s)
        record['early_purchase_sessions_excluded_from_models'] = int(s.early_purchase.sum())
        record['eligible_sessions'] = int((~s.early_purchase).sum())
        sessions.append(s)
        audit.append(record)
        manifest.append({'path': relative, 'revision': metadata['sha'], 'bytes': p.stat().st_size,
                         'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                         'url': f"https://huggingface.co/datasets/mercari-us/merrec/resolve/{metadata['sha']}/{relative}",
                         'month_shard_count': len(paths)})
    all_sessions = pd.concat(sessions, ignore_index=True)
    assert not all_sessions.duplicated(KEY).any()
    all_sessions.to_parquet(ROOT / 'data/sessions.parquet', index=False)
    pd.DataFrame(audit).to_csv(ROOT / 'outputs/data_quality.csv', index=False)
    (ROOT / 'data/manifest.json').write_text(json.dumps({'seed': 42, 'sampling': 'One shard uniformly selected per month, sequential random.Random(42) draws; not an event or session random sample.', 'files': manifest}, indent=2))
    print('Saved', len(all_sessions), 'sessions', flush=True)
    return all_sessions


if __name__ == '__main__':
    prepare()
