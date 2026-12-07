# %% [markdown]
# # Customer Purchase Behavior in E-Commerce
# **CS-381 Final Project · Adelyn Li (ml9007), Xingye Chen (xc2735)**
#
# 1. Which early behaviors and product attributes are associated with later purchase?
# 2. Do category differences remain after controlling for other measured factors?
# 3. How does shopping behavior differ between holidays and regular days?
# 4. Can early activities identify behavioral groups and predict subsequent purchases?
#
# Data: one pinned MerRec shard per month, July–September 2023. Results describe the sampled records and are observational. Preprocessing uses pandas; modeling uses scikit-learn.

# %% [markdown]
# ## Data and study populations
# One event row is an interaction. A session combines records with the same `(user_id, session_id)`; its observed start is the earliest recorded event, not a verified login time. Timestamps are interpreted as UTC.
#
# Descriptions use all retained sessions. Prediction uses sessions without a completed purchase (`buy_comp`) at elapsed time ≤300 seconds, retaining both later purchasers and observed non-purchasers. Predictors use only that early window; the target is a purchase recorded afterward in the same session. Short sessions remain observed negatives.
#
# Run from the project root with `requirements.txt` installed. Missing raw files can be fetched with `scripts/download_data.py`. Outputs are saved in `outputs/explainable/`.

# %% [definitions]
from pathlib import Path
from tempfile import gettempdir
import os, json, hashlib
os.environ.setdefault('MPLCONFIGDIR', str(Path(gettempdir()) / 'cs381-explainable-mpl'))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, precision_recall_curve, confusion_matrix, silhouette_score,
    PrecisionRecallDisplay)
from threadpoolctl import threadpool_limits
ROOT = Path.cwd()
if not (ROOT / 'data/manifest.json').is_file():
    raise FileNotFoundError('Run from the project folder containing data/manifest.json')
OUT = ROOT / 'outputs/explainable'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
# Limit parallel numerical work for reproducible local execution.
limiter = threadpool_limits(limits=2)
plt.rcParams.update({'figure.figsize': (8, 4), 'axes.spines.top': False,
                     'axes.spines.right': False})
def table(frame, name, columns=None):
    frame.to_csv(OUT / f'{name}.csv', index=False)
    display((frame if columns is None else frame[columns]).round(4))
    return frame
def finish(name):
    plt.tight_layout()
    plt.savefig(OUT / f'{name}.png', dpi=150, bbox_inches='tight')
    plt.show()

# %% [definitions]
KEY = ['user_id', 'session_id']
EVENTS = {'item_view': 'views', 'item_like': 'likes',
          'item_add_to_cart_tap': 'carts', 'offer_make': 'offers',
          'buy_start': 'checkouts', 'buy_comp': 'purchases'}
COLUMNS = KEY + ['sequence_id', 'sequence_length', 'stime', 'event_id',
                 'item_id', 'price', 'c0_name', 'item_condition_name']

WINDOWS = (120, 300, 600)
ITEM_KEY = KEY + ['item_id']
ABLATIONS = {
    'all_features': (),
    'without_checkout': ('checkouts',),
    'without_checkout_and_cart': ('checkouts', 'carts'),
    'without_behavior': ('views', 'likes', 'carts', 'offers', 'checkouts',
                         'unique_items', 'active_seconds'),
    'without_product': ('log_mean_view_price', 'price_missing_share',
                        'category', 'condition'),
    'without_calendar': ('holiday', 'hour', 'month', 'weekday'),
}
HOLIDAYS = {'2023-07-04': 'Independence Day', '2023-09-04': 'Labor Day'}

# %% [definitions]
def mode_by_session(frame, column):
    counts = frame.groupby(KEY + [column]).size().rename('count').reset_index()
    counts = counts.sort_values(KEY + ['count', column], ascending=[True, True, False, True])
    return counts.drop_duplicates(KEY).set_index(KEY)[column]

def make_sessions(events, window_seconds=300):
    """Use events through the cutoff for features and later purchases for the target."""
    e = events.sort_values(KEY + ['stime', 'event_id', 'item_id']).copy()
    g = e.groupby(KEY, sort=False)
    e['elapsed'] = (e.stime - g.stime.transform('min')).dt.total_seconds()
    s = g.agg(start=('stime', 'min'), end=('stime', 'max'),
              total_events=('event_id', 'size'))
    for event, name in EVENTS.items():
        times = e[e.event_id.eq(event)].groupby(KEY).stime.min()
        s['first_' + name] = times
    s['any_purchase'] = s.first_purchases.notna().astype(int)
    early = e[e.elapsed.le(window_seconds)].copy()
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
                   ((s.first_purchases - s.start).dt.total_seconds() > window_seconds)).astype(int)
    # Drop timezone metadata for formatting while preserving the clock date.
    s['date'] = s.start.dt.tz_localize(None).dt.strftime('%Y-%m-%d')
    s['month'] = s.date.str.slice(0, 7)
    s['weekday'] = s.start.dt.day_name()
    s['hour'] = s.start.dt.hour
    s['holiday'] = s.date.isin(['2023-07-04', '2023-09-04']).astype(int)
    s['holiday_window'] = s.date.between('2023-07-01', '2023-07-04') | s.date.between('2023-09-02', '2023-09-04')
    s['log_mean_view_price'] = np.log1p(s.mean_view_price)
    s['duration_minutes'] = (s.end - s.start).dt.total_seconds() / 60
    return s.reset_index()

# %% [definitions]
def iter_clean_shards():
    """Read only manifest-pinned files and record all exclusions."""
    manifest = json.loads((ROOT / 'data/manifest.json').read_text())
    for entry in manifest['files']:
        relative = entry['path']
        month = relative.split('/')[0]
        p = ROOT / 'data/raw' / relative.replace('/', '_')
        if not p.is_file():
            raise FileNotFoundError(f'{p}: run scripts/download_data.py first')
        if hashlib.sha256(p.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Checksum mismatch: {p.name}')
        e = pd.read_parquet(p, columns=COLUMNS)
        record = {'month': month, 'raw_rows': len(e)}
        if e.empty or not e.user_id.is_monotonic_increasing:
            raise ValueError('Expected a nonempty shard sorted by user')
        edge_users = {e.user_id.iloc[0], e.user_id.iloc[-1]}
        seq = e.groupby(['user_id', 'sequence_id']).agg(
            n=('stime', 'size'), expected=('sequence_length', 'first'))
        bad_users = set(seq.loc[seq.n.ne(seq.expected)].index.get_level_values('user_id'))
        e = e.loc[~e.user_id.isin(edge_users | bad_users)].copy()
        record['boundary_or_incomplete_rows_removed'] = record['raw_rows'] - len(e)
        e['stime'] = pd.to_datetime(e.stime, utc=True, errors='coerce')
        n = len(e)
        e = e.dropna(subset=KEY + ['stime', 'event_id', 'item_id'])
        record['missing_required_rows_removed'] = n - len(e)
        if not set(e.event_id).issubset(EVENTS):
            raise ValueError('Review unrecognized event types before proceeding')
        n = len(e)
        e = e.drop_duplicates(COLUMNS)
        record['exact_duplicates_removed'] = n - len(e)
        e['price'] = pd.to_numeric(e.price, errors='coerce')
        invalid = e.price.le(0) | ~np.isfinite(e.price)
        record['invalid_or_missing_prices'] = int(invalid.sum())
        e.loc[invalid, 'price'] = np.nan
        for col in ['c0_name', 'item_condition_name']:
            e[col] = e[col].fillna('Unknown').replace(r'^\s*$', 'Unknown', regex=True)
        yield month, e, record

def monthly_session_mask(sessions, month):
    begin = pd.Timestamp(month, tz='UTC')
    finish = begin + pd.offsets.MonthBegin(1)
    return (sessions.start.ge(begin + pd.Timedelta(days=1)) &
            sessions.end.lt(finish - pd.Timedelta(days=1)))

def cart_items(events):
    """One observation per item added to a cart within each session."""
    first_cart = (events.loc[events.event_id.eq('item_add_to_cart_tap')]
                  .sort_values('stime', kind='stable')
                  .drop_duplicates(ITEM_KEY)
                  .set_index(ITEM_KEY))
    purchases = events.loc[events.event_id.eq('buy_comp')].groupby(ITEM_KEY).stime.max()
    first_checkout = events.loc[events.event_id.eq('buy_start')].groupby(ITEM_KEY).stime.min()
    items = first_cart[['stime', 'price', 'c0_name', 'item_condition_name']].copy()
    items['purchased'] = purchases.reindex(items.index).gt(items.stime)
    items['prior_checkout'] = first_checkout.reindex(items.index).lt(items.stime)
    return items.reset_index()

# Event labels describe recorded actions, not inferred customer intentions.
PATH_EVENTS = dict(zip(EVENTS, ['view','like','cart','offer','checkout','purchase']))

def behavioral_sequences(events):
    """Collapse repeated states; simultaneous different actions stay an unordered block."""
    if events.empty:
        return pd.DataFrame(columns=KEY + ['sequence','mixed_timestamp'])
    e = events[KEY + ['stime','event_id']].copy()
    e['action'] = e.event_id.map(PATH_EVENTS)
    blocks = e.groupby(KEY + ['stime']).action.agg(lambda x: '+'.join(sorted(set(x)))).rename('token').reset_index()
    blocks['mixed_timestamp'] = blocks.token.str.contains('+', regex=False)
    mixed = blocks.groupby(KEY).mixed_timestamp.any()
    previous = blocks.groupby(KEY).token.shift()
    changes = blocks.loc[blocks.token.ne(previous)]
    sequences = changes.groupby(KEY).token.agg(' '.join).rename('sequence')
    return sequences.to_frame().join(mixed).reset_index()

def purchase_path_inputs(events, retained):
    """Return all-purchaser descriptions and early-only sequences for every retained session."""
    e = events.merge(retained[KEY + ['start','first_purchases']], on=KEY, validate='many_to_one')
    before = e.loc[e.first_purchases.notna() & e.stime.lt(e.first_purchases)]
    paths = behavioral_sequences(before).set_index(KEY)
    buyers = retained.loc[retained.any_purchase.eq(1),
        KEY + ['start','first_purchases','month','holiday']].set_index(KEY).copy()
    buyers = buyers.join(paths)
    buyers['sequence'] = buyers.sequence.fillna('')
    buyers['mixed_timestamp'] = buyers.mixed_timestamp.astype('boolean').fillna(False).astype(bool)
    buyers['decision_minutes'] = (buyers.first_purchases - buyers.start).dt.total_seconds() / 60
    buyers['prepurchase_events'] = before.groupby(KEY).size().reindex(buyers.index, fill_value=0)
    at_purchase = e.loc[e.event_id.eq('buy_comp') & e.stime.eq(e.first_purchases)]
    def label_at_first_purchase(series):
        labels = sorted(series.unique())
        return labels[0] if len(labels) == 1 else 'Multiple labels at first purchase'
    attributes = at_purchase.groupby(KEY).agg(
        purchased_category=('c0_name', label_at_first_purchase),
        purchased_condition=('item_condition_name', label_at_first_purchase),
        purchased_price=('price','median'), purchased_items_at_first_time=('item_id','nunique'))
    buyers = buyers.join(attributes)
    simultaneous = e.loc[e.first_purchases.notna() & e.stime.eq(e.first_purchases) & e.event_id.ne('buy_comp')]
    buyers['other_action_at_purchase_time'] = buyers.index.isin(pd.MultiIndex.from_frame(simultaneous[KEY]))
    early = e.loc[(e.stime - e.start).dt.total_seconds().le(300)]
    early = behavioral_sequences(early)
    # Presence-pairs discard order and multiplicity, controlling for co-occurrence interactions.
    from itertools import combinations
    def presence_pairs(sequence):
        actions = sorted(set(sequence.replace('+',' ').split()))
        return ' '.join('|'.join(pair) for pair in combinations(actions,2))
    early['presence_pairs'] = early.sequence.map(presence_pairs)
    return buyers.reset_index(), early.rename(columns={'sequence':'early_sequence'})

def readable_path(sequence):
    return sequence.replace(' ', ' → ') if sequence else '[No earlier recorded event]'


def load_inputs():
    windows = {seconds: [] for seconds in WINDOWS}
    carts, audit, purchase_paths, early_paths = [], [], [], []
    for month, events, record in iter_clean_shards():
        for seconds in WINDOWS:
            sessions = make_sessions(events, window_seconds=seconds)
            retained = sessions.loc[monthly_session_mask(sessions, month)]
            windows[seconds].append(retained)
        buyers, early = purchase_path_inputs(events, retained)
        purchase_paths.append(buyers)
        early_paths.append(early)
        record['retained_sessions'] = len(retained)
        record['monthly_boundary_sessions_removed'] = len(sessions) - len(retained)
        audit.append(record)
        carts.append(cart_items(events).merge(
            retained[KEY], on=KEY, how='inner', validate='many_to_one'))
    sessions_by_window = {
        seconds: pd.concat(frames, ignore_index=True).set_index(KEY, verify_integrity=True)
        for seconds, frames in windows.items()
    }
    return (sessions_by_window, pd.concat(carts, ignore_index=True), pd.DataFrame(audit),
            pd.concat(purchase_paths, ignore_index=True), pd.concat(early_paths, ignore_index=True))

# %%
windows, cart_observations, audit, purchase_paths, early_paths = load_inputs()
sessions = windows[300].reset_index()
assert not sessions.duplicated(KEY).any()
cohort = sessions.loc[~sessions.early_purchase].copy().reset_index(drop=True)
original_keys = cohort[KEY].copy()
cohort = cohort.merge(early_paths[KEY + ['early_sequence','presence_pairs']], on=KEY, validate='one_to_one')
pd.testing.assert_frame_equal(cohort[KEY], original_keys)
assert not cohort.early_sequence.str.contains('purchase').any()
assert len(purchase_paths) == sessions.any_purchase.sum()

table(audit, 'data_quality')
groups = np.select([sessions.early_purchase, sessions.target.eq(1)],
                   ['Purchase within five minutes', 'No early purchase; later purchase'],
                   default='No recorded purchase')
cohort_flow = pd.Series(groups).value_counts().rename_axis('group').reset_index(name='sessions')
cohort_flow['share_percent'] = 100 * cohort_flow.sessions / len(sessions)
table(cohort_flow, 'cohort_flow')
monthly = sessions.groupby('month').agg(sessions=('user_id','size'), early_purchases=('early_purchase','sum'))
monthly['no_early_purchase'] = monthly.sessions - monthly.early_purchases
monthly['early_purchase_percent'] = 100 * monthly.early_purchases / monthly.sessions
table(monthly.reset_index(), 'monthly_eligibility')
display(Markdown(f"**Analysis and conclusion.** {len(sessions):,} sessions remain after cleaning. "
    f"The prediction cohort contains {len(cohort):,} sessions: {cohort.target.sum():,} later purchasers "
    f"and {cohort.target.eq(0).sum():,} observed non-purchasers. Both outcomes remain in the model data."))

# %% [definitions]
def rate_table(frame, group, target='target'):
    result = frame.groupby(group, observed=True)[target].agg(
        sessions='size', purchases='sum', rate='mean').reset_index()
    # Wilson intervals are descriptive binomial intervals; repeated-user dependence is not modeled here.
    n, p, z = result.sessions, result.rate, 1.96
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    result['low'], result['high'] = np.clip(center-half, 0, 1), np.clip(center+half, 0, 1)
    return result

# %% [markdown]
# ## RQ3 How does shopping behavior differ between holidays and regular days?
# Use all retained sessions, including early purchasers. Compare full-session purchase rates, early behavior and daily traffic. Holiday controls are pooled nonholiday dates and same-month/same-weekday dates outside holiday windows.
#
# The ordered view → cart → purchase path is session-level; the items may differ. Holiday comparisons are descriptive, with two observed holidays and no campaign-exposure controls.

# %%
daily = rate_table(sessions, 'date', 'any_purchase')
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(pd.to_datetime(daily.date), daily.sessions)
axes[0].set_ylabel('Recorded sessions')
axes[1].plot(pd.to_datetime(daily.date), daily.rate * 100)
axes[1].set_ylabel('Purchase sessions (%)')
for ax in axes:
    for day in HOLIDAYS:
        ax.axvline(pd.Timestamp(day), color='tomato', linestyle='--')
finish('daily_patterns')
view = sessions.first_views.notna()
cart = view & sessions.first_carts.ge(sessions.first_views)
purchase = cart & sessions.first_purchases.gt(sessions.first_carts)
funnel = table(pd.DataFrame({'stage': ['All', 'View', 'View → cart', 'View → cart → purchase'],
    'sessions': [len(sessions), view.sum(), cart.sum(), purchase.sum()]}), 'session_funnel')
funnel.plot.barh(x='stage', y='sessions', legend=False)
plt.xlabel('Sessions; items may differ')
finish('funnel')

# %%
def holiday_controls(sessions):
    """Compare each holiday with pooled, then same-month weekday controls."""
    daily = sessions.groupby('date').agg(
        sessions=('any_purchase', 'size'), purchases=('any_purchase', 'sum'),
        holiday_window=('holiday_window', 'max'),
    )
    daily.index = pd.to_datetime(daily.index)
    rows = []
    for date, name in HOLIDAYS.items():
        day = pd.Timestamp(date)
        holiday = daily.loc[daily.index == day]
        pooled = daily.loc[~daily.index.isin(pd.to_datetime(list(HOLIDAYS)))]
        matched = daily.loc[
            ~daily.holiday_window & (daily.index.to_period('M') == day.to_period('M'))
            & (daily.index.dayofweek == day.dayofweek)]
        for control, dates in [('pooled_nonholiday', pooled), ('same_month_weekday', matched)]:
            holiday_n, holiday_purchases = holiday[['sessions', 'purchases']].sum()
            control_n, control_purchases = dates[['sessions', 'purchases']].sum()
            holiday_rate = holiday_purchases / holiday_n if holiday_n else np.nan
            control_rate = control_purchases / control_n if control_n else np.nan
            rows.append({
                'holiday': name, 'holiday_date': date, 'control': control,
                'control_dates': ', '.join(dates.index.strftime('%Y-%m-%d')),
                'control_days': len(dates), 'holiday_sessions': holiday_n,
                'holiday_purchases': holiday_purchases, 'control_sessions': control_n,
                'control_purchases': control_purchases, 'holiday_rate': holiday_rate,
                'control_rate': control_rate, 'difference_percentage_points':
                100 * (holiday_rate - control_rate),
            })
    return pd.DataFrame(rows)


holiday_comparison = holiday_controls(sessions.set_index(KEY))
table(holiday_comparison.drop(columns='control_dates'), 'holiday_controls')
table(holiday_comparison.loc[holiday_comparison.control.eq('same_month_weekday'),
      ['holiday', 'control_dates']], 'matched_dates')
holiday_plot = holiday_comparison.pivot(index='holiday', columns='control', values='control_rate')
holiday_plot['holiday'] = holiday_comparison.groupby('holiday').holiday_rate.first()
(100 * holiday_plot[['holiday', 'pooled_nonholiday', 'same_month_weekday']]).plot.bar(rot=0)
plt.ylabel('Full-session purchase rate (%)')
finish('holiday_controls')
behavior = sessions.assign(early_cart=sessions.carts.gt(0), early_checkout=sessions.checkouts.gt(0))
table(behavior.groupby('holiday').agg(sessions=('user_id','size'), observed_days=('date','nunique'),
    early_cart_share=('early_cart','mean'), early_checkout_share=('early_checkout','mean'),
    mean_early_views=('views','mean'), mean_early_active_seconds=('active_seconds','mean')).reset_index(),
    'holiday_behavior')

# %%
holiday_findings = []
for name, group in holiday_comparison.groupby('holiday', sort=False):
    pooled = group.loc[group.control.eq('pooled_nonholiday')].iloc[0]
    matched = group.loc[group.control.eq('same_month_weekday')].iloc[0]
    holiday_findings.append(f"{name}: {100*matched.holiday_rate:.3f}% ({int(matched.holiday_purchases)} purchases), "
        f"versus {100*pooled.control_rate:.3f}% pooled and {100*matched.control_rate:.3f}% calendar-matched.")
display(Markdown('**Analysis and conclusion.** ' + ' '.join(holiday_findings) +
    ' The comparator changes the Independence Day interpretation; the two holidays should not be pooled into a general causal claim.'))

# %% [markdown]
# ## RQ1–3 Purchase Path Analysis What actually precedes purchase?
# The original funnel is one selected engagement branch. Here every retained purchase session contributes one path ending at its **first** recorded purchase, including purchases within five minutes. Later repeat purchases and post-purchase actions do not create additional observations.
#
# Use events **strictly before** that purchase timestamp. Different actions at one timestamp are an unordered `+` block; they are not alphabetically assigned a temporal order. Collapse consecutive identical blocks (repeated views become one view state), retaining raw event counts and decision time separately. Paths are session-level and may involve different items. No earlier recorded action does not imply an impulsive purchase or complete upstream tracking.
#
# Inspect every exact compressed sequence first. Name supported paths literally from their observed actions; paths with ≥20 purchase sessions are shown separately and the rest remain `Other observed paths`. This is a reporting-support rule, not a psychological segmentation or an outcome model. All exact paths are exported.

# %%
path_counts = purchase_paths.sequence.value_counts().rename_axis('sequence').reset_index(name='purchase_sessions')
path_counts['path'] = path_counts.sequence.map(readable_path) + ' → purchase'
path_counts['share_percent'] = 100 * path_counts.purchase_sessions / len(purchase_paths)
path_counts['cumulative_percent'] = path_counts.share_percent.cumsum()
path_counts.to_csv(OUT/'purchase_path_exact_distribution.csv', index=False)
table(path_counts.head(12), 'purchase_path_leading_exact', ['path','purchase_sessions','share_percent','cumulative_percent'])
supported_paths = set(path_counts.loc[path_counts.purchase_sessions.ge(20),'sequence'])
purchase_paths['pattern'] = purchase_paths.sequence.map(
    lambda value: readable_path(value) + ' → purchase' if value in supported_paths else 'Other observed paths (<20 each)')
pattern_summary = purchase_paths.groupby('pattern').agg(
    purchase_sessions=('user_id','size'), median_decision_minutes=('decision_minutes','median'),
    decision_q25=('decision_minutes',lambda x:x.quantile(.25)),
    decision_q75=('decision_minutes',lambda x:x.quantile(.75)),
    median_preceding_events=('prepurchase_events','median')).reset_index().sort_values('purchase_sessions',ascending=False)
pattern_summary['share_percent'] = 100 * pattern_summary.purchase_sessions / len(purchase_paths)
table(pattern_summary, 'purchase_path_patterns')
purchase_paths.to_csv(OUT/'purchase_paths.csv', index=False)
import textwrap
plt.figure(figsize=(10,7))
plt.barh([textwrap.fill(value,55) for value in pattern_summary.pattern[::-1]], pattern_summary.purchase_sessions[::-1])
plt.xlabel('Purchase sessions; one path to first recorded purchase per session')
finish('purchase_path_distribution')
display(Markdown(f"**Analysis and conclusion.** {len(purchase_paths):,} purchase sessions have "
    f"{len(path_counts)} distinct compressed paths. The most common is **{path_counts.iloc[0]['path']}** "
    f"({path_counts.iloc[0].purchase_sessions} sessions, {path_counts.iloc[0].share_percent:.1f}%). "
    f"{len(supported_paths)} paths meet the ≥20-session display rule, covering "
    f"{100*purchase_paths.sequence.isin(supported_paths).mean():.1f}% of purchasers. "
    f"{int(purchase_paths.mixed_timestamp.sum())} sessions contain mixed-action timestamps before purchase; "
    f"{int(purchase_paths.other_action_at_purchase_time.sum())} have another action exactly at the purchase time, which is excluded. "
    'Recorded purchase paths are more varied than a single view–cart funnel; checkout-only prefixes may reflect observation boundaries or previous-session activity.'))

# %% [markdown]
# ### How do purchase patterns vary by product, elapsed decision time and shopping period?
# Product attributes below describe the item(s) purchased at the first purchase timestamp and are **descriptive only**, never predictors. If multiple first-time purchased items differ in category/condition, retain an explicit multiple-label group and use their median price. Price quartiles come from observed purchase prices; category displays keep the five most common purchased categories plus a remainder.
#
# Report the three most frequent exact paths from the distribution above and their remaining share within each attribute/period group; export the full pattern mixture and counts as well. Exploratory range summaries use attribute groups with ≥50 purchase sessions and report the largest share spread among the three leading paths; all sparse groups remain in the tables. Decision time is the recorded span from first event to first purchase, not unobserved deliberation time. These comparisons condition on purchase and are **not conversion rates**. The two holidays contain few purchases and cannot establish a general holiday effect.

# %%
leading_sequences = path_counts.sequence.head(3).tolist()
leading_names = [readable_path(value) + ' → purchase' for value in leading_sequences]
top_categories = purchase_paths.purchased_category.value_counts().head(5).index
purchase_paths['category_group'] = purchase_paths.purchased_category.where(
    purchase_paths.purchased_category.isin(top_categories), 'Other purchased categories')
purchase_paths['price_quartile'] = pd.qcut(purchase_paths.purchased_price,4,duplicates='drop').astype('string').fillna('Unknown')
purchase_paths['shopping_period'] = purchase_paths.holiday.map({0:'Nonholiday',1:'Holiday (two dates)'})
comparisons = []
for dimension in ['category_group','purchased_condition','price_quartile','month','shopping_period']:
    full_mix = purchase_paths.groupby([dimension,'pattern'],observed=True).size().rename('purchases').reset_index()
    full_mix['within_group_percent'] = 100 * full_mix.purchases / full_mix.groupby(dimension).purchases.transform('sum')
    full_mix.to_csv(OUT/f'purchase_path_mix_{dimension}.csv',index=False)
    for group, data in purchase_paths.groupby(dimension,observed=True):
        row = dict(dimension=dimension, group=str(group), purchase_sessions=len(data))
        for number, sequence in enumerate(leading_sequences,1):
            row[f'path_{number}_percent'] = 100 * data.sequence.eq(sequence).mean()
        row['remaining_percent'] = 100 - sum(row[f'path_{i}_percent'] for i in [1,2,3])
        comparisons.append(row)
path_comparisons = table(pd.DataFrame(comparisons), 'purchase_path_attribute_period_comparisons')
for number,name in enumerate(leading_names,1): print(f'Path {number}: {name}')
time_findings = []
for name in leading_names:
    row = pattern_summary.loc[pattern_summary.pattern.eq(name)].iloc[0]
    time_findings.append(f"{name}: median {row.median_decision_minutes:.2f} minutes "
        f"(IQR {row.decision_q25:.2f}–{row.decision_q75:.2f}).")
attribute_findings = []
# Summarize observed ranges, not significance: retain only groups with >=50 buyers here.
# Every group, including sparse ones, remains in the full tables.
for dimension in ['category_group','purchased_condition','price_quartile','month']:
    groups = path_comparisons.loc[path_comparisons.dimension.eq(dimension) & path_comparisons.purchase_sessions.ge(50)]
    columns = [f'path_{i}_percent' for i in [1,2,3]]
    spread = groups[columns].max() - groups[columns].min()
    selected = spread.idxmax()
    number = int(selected.split('_')[1])
    low, high = groups.loc[groups[selected].idxmin()], groups.loc[groups[selected].idxmax()]
    attribute_findings.append(f"{dimension}: among the three leading paths, the largest observed spread is "
        f"for {leading_names[number-1]}: {low[selected]:.1f}% in {low.group} (n={int(low.purchase_sessions)}) "
        f"versus {high[selected]:.1f}% in {high.group} (n={int(high.purchase_sessions)}).")
holidays = path_comparisons.loc[path_comparisons.dimension.eq('shopping_period')].set_index('group')
holiday,regular = holidays.loc['Holiday (two dates)'],holidays.loc['Nonholiday']
period_finding = (f"For {leading_names[0]}, holiday and nonholiday shares are "
    f"{holiday.path_1_percent:.1f}% (n={int(holiday.purchase_sessions)}) and "
    f"{regular.path_1_percent:.1f}% (n={int(regular.purchase_sessions)}).")
display(Markdown('**Analysis and conclusion.** ' + ' '.join(time_findings)))
display(Markdown(' '.join(attribute_findings) + ' ' + period_finding +
    ' These are exploratory, purchaser-conditioned ranges, not adjusted conversion effects or significance tests. '
    'The monthly shards may have different customer mixes, and 17 holiday purchases are insufficient for broad holiday claims.'))


# %% [markdown]
# ### Supplementary question Which cart items have an observed same-session purchase?
# Use one observation per user/session/item at its first cart event. Conversion requires a purchase of that same item strictly afterward. This population includes early purchasers and differs from the five-minute prediction cohort.

# %%
cart_observations['price_band'] = pd.cut(cart_observations.price,
    [0, 10, 25, 50, 100, np.inf], include_lowest=True).astype('string').fillna('Unknown')
table(rate_table(cart_observations, 'price_band', 'purchased'), 'cart_price_rates')
table(rate_table(cart_observations, 'item_condition_name', 'purchased'), 'cart_condition_rates')
print(f'{cart_observations.purchased.sum():,} / {len(cart_observations):,} cart-item observations converted in session')
display(Markdown(f"**Analysis and conclusion.** {cart_observations.purchased.sum():,} of "
    f"{len(cart_observations):,} cart-item observations converted within the session "
    f"({100*cart_observations.purchased.mean():.2f}%). Non-conversion in this window does not establish permanent abandonment."))

# %% [markdown]
# ## RQ4 Can the first five minutes predict subsequent purchases?
# Compare unweighted Logistic Regression, a Decision Tree and a majority baseline. Hold out users in approximately 64/16/20 fit/validation/test proportions. Select parameters by AP in three-fold grouped CV within fit users; fit imputation, scaling and encoding inside each pipeline. Select the recall-oriented F2 threshold on validation users only.
#
# Report accuracy, precision, recall and F1, plus AP and alert counts for rare purchases. A threshold changes classification decisions, not ranking. Balanced tree scores are not calibrated purchase risks.

# %% [definitions]
NUMERIC = ['views', 'likes', 'carts', 'offers', 'checkouts', 'unique_items',
           'active_seconds', 'log_mean_view_price', 'price_missing_share', 'holiday', 'hour']
CATEGORICAL = ['category', 'condition', 'month', 'weekday']
FEATURES = NUMERIC + CATEGORICAL
BEHAVIOR = ['views', 'likes', 'carts', 'offers', 'checkouts', 'unique_items', 'active_seconds']
assert set(FEATURES).isdisjoint({'target', 'purchases', 'total_events', 'end', 'duration_minutes',
                                'any_purchase', 'user_id', 'session_id', 'sequence_length'})

# %% [definitions]
def make_model(estimator, features=FEATURES):
    numeric = [name for name in NUMERIC if name in features]
    categorical = [name for name in CATEGORICAL if name in features]
    preprocess = ColumnTransformer([
        ('num', Pipeline([
            ('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
            ('scale', StandardScaler())]), numeric),
        ('cat', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False), categorical)
    ], verbose_feature_names_out=False)
    return Pipeline([('prep', preprocess), ('model', estimator)])

def split_users(frame):
    outer = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    dev_idx, test_idx = next(outer.split(frame, groups=frame.user_id))
    dev = frame.iloc[dev_idx]
    fit_idx, val_idx = next(outer.split(dev, groups=dev.user_id))
    return {'fit': dev.iloc[fit_idx].copy(), 'validation': dev.iloc[val_idx].copy(),
            'test': frame.iloc[test_idx].copy()}

def check_splits(parts):
    names = list(parts)
    for i, name in enumerate(names):
        if parts[name].target.nunique() != 2:
            raise ValueError(f'{name} must have both classes; redesign split without inspecting test scores')
        for other in names[i+1:]:
            assert set(parts[name].user_id).isdisjoint(parts[other].user_id)

def select_threshold(labels, scores):
    if pd.Series(labels).nunique() != 2:
        raise ValueError('Threshold tuning requires both classes')
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    denominator = 4*precision[:-1] + recall[:-1]
    f2 = np.divide(5*precision[:-1]*recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    candidates = pd.DataFrame({'threshold': thresholds, 'f2': f2})
    # A larger threshold wins exact ties, choosing fewer alerts.
    return float(candidates.sort_values(['f2','threshold'], ascending=False).iloc[0].threshold)

def metrics(labels, scores, threshold):
    y = np.asarray(labels, dtype=int)
    pred = np.asarray(scores) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(threshold=threshold, sessions=len(y), purchases=int(y.sum()), alerts=int(pred.sum()),
        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
        accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0),
        recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0),
        f2=5*tp/(4*y.sum()+pred.sum()) if 4*y.sum()+pred.sum() else 0.,
        average_precision=average_precision_score(y,scores) if y.sum() else np.nan)

# %%
parts = split_users(cohort)
check_splits(parts)
fit, validation, test = [parts[k] for k in ('fit','validation','test')]
user_sets = {k: set(v.user_id) for k,v in parts.items()}
table(pd.DataFrame([dict(split=k, sessions=len(v), users=v.user_id.nunique(),
    purchases=int(v.target.sum()), prevalence=v.target.mean()) for k,v in parts.items()]), 'split_summary')
pd.concat([v[KEY].assign(split=k) for k,v in parts.items()]).to_csv(OUT/'split_membership.csv', index=False)

# %%
cv = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(
    fit[FEATURES], fit.target, groups=fit.user_id))
for tr, va in cv:
    check_splits({'train':fit.iloc[tr], 'validation':fit.iloc[va]})
candidates = {
    'Logistic': (LogisticRegression(max_iter=2000, random_state=SEED), {'model__C':[.1,1]}),
    'Tree': (DecisionTreeClassifier(random_state=SEED), {'model__max_depth':[3,5],
        'model__min_samples_leaf':[50,100], 'model__class_weight':[None,'balanced']})}
models, thresholds, selection, rows = {}, {}, [], []
for name, (estimator, grid) in candidates.items():
    print('Training', name, flush=True)
    search = GridSearchCV(make_model(estimator), grid, scoring='average_precision', cv=cv, n_jobs=1)
    search.fit(fit[FEATURES], fit.target)
    models[name] = search.best_estimator_
    selection.append(dict(model=name, cv_ap=search.best_score_, parameters=str(search.best_params_)))
    pd.DataFrame(search.cv_results_).to_csv(OUT/f'cv_{name.lower()}.csv', index=False)
    validation_scores = models[name].predict_proba(validation[FEATURES])[:,1]
    thresholds[name] = select_threshold(validation.target, validation_scores)
    scores = models[name].predict_proba(test[FEATURES])[:,1]
    for policy, cutoff in [('default', .5), ('validation_F2', thresholds[name])]:
        rows.append(dict(model=name, policy=policy, **metrics(test.target,scores,cutoff)))
majority = DummyClassifier(strategy='most_frequent').fit(fit[FEATURES],fit.target)
rows.append(dict(model='Majority', policy='default',
    **metrics(test.target,majority.predict_proba(test[FEATURES])[:,1],.5)))
selection = table(pd.DataFrame(selection), 'model_selection')
results = table(pd.DataFrame(rows), 'model_metrics',
    ['model','policy','threshold','accuracy','precision','recall','f1','average_precision','tp','fp'])
test_scores = {name: model.predict_proba(test[FEATURES])[:,1] for name,model in models.items()}
predictions = test[KEY+['target']].copy()
for name, scores in test_scores.items():
    predictions[f'{name}_score'] = scores
predictions.to_csv(OUT/'test_predictions.csv', index=False)

# %%
fig, axes = plt.subplots(1,2,figsize=(11,4))
for name,scores in test_scores.items():
    PrecisionRecallDisplay.from_predictions(test.target,scores,name=name,ax=axes[0])
axes[0].axhline(test.target.mean(), color='gray', linestyle='--', label='Prevalence')
axes[0].legend()
plot = results.loc[results.model.ne('Majority')].copy()
plot['rule'] = plot.model + ' / ' + plot.policy
plot.set_index('rule')[['precision','recall','f1']].plot.bar(ax=axes[1],rot=25)
finish('prediction_tradeoffs')
fig, axes = plt.subplots(1,2,figsize=(9,3))
for ax,(name,scores) in zip(axes,test_scores.items()):
    matrix = confusion_matrix(test.target,scores >= thresholds[name],labels=[0,1])
    ax.imshow(matrix,cmap='Blues')
    for (r,c),value in np.ndenumerate(matrix): ax.text(c,r,str(value),ha='center',va='center')
    ax.set(title=f'{name}: validation F2 rule',xlabel='Predicted',ylabel='Observed',xticks=[0,1],yticks=[0,1])
finish('confusion_matrices')

# %%
model_findings = []
for _, row in results.loc[results.policy.eq('validation_F2')].iterrows():
    model_findings.append(f"{row.model}: AP {row.average_precision:.4f}, F1 {row.f1:.3f}, "
        f"{int(row.tp)}/{int(row.purchases)} purchasers detected with {int(row.alerts)} alerts ({int(row.fp)} false alerts).")
display(Markdown('**Analysis and conclusion.** ' + ' '.join(model_findings) +
    ' Both detect some later purchases, with substantial misses and false alerts. The majority baseline detects none despite high accuracy.'))

# %% [markdown]
# ### RQ4 Do early sequence patterns distinguish purchasers and non-purchasers?
# Full pre-purchase paths cannot define conversion denominators: they stop at purchase for buyers and have no equivalent stopping time for nonbuyers. Instead compare the same first-five-minute window among **all eligible sessions**, with the same >5-minute target. Keep every exact early-sequence label with ≥100 fit sessions, using fit-user frequency alone, then report test-user rates for those labels plus a remainder. No purchase outcome selects these labels. Binomial intervals are descriptive and ignore repeated-user dependence.

# %%
early_frequency = fit.early_sequence.value_counts()
early_common = set(early_frequency.loc[early_frequency.ge(100)].index)
early_test = test.assign(early_pattern=test.early_sequence.map(
    lambda value: readable_path(value) if value in early_common else 'Other early sequences'))
early_conversion = table(rate_table(early_test,'early_pattern').sort_values('sessions',ascending=False), 'early_path_test_conversion')
early_coverage = sum(fit.early_sequence.isin(early_common)) / len(fit)
display(Markdown(f"**Analysis and conclusion.** {len(early_common)} fit-frequency labels cover {100*early_coverage:.1f}% of fit sessions. "
    f"The test comparisons include all {len(test):,} sessions: {int(test.target.sum())} later purchasers "
    f"and {int(test.target.eq(0).sum())} observed non-purchasers. "
    'These are early-pattern conversion rates with a common observation window, unlike the purchaser-only path mixtures above.'))

# %% [markdown]
# ### RQ4 Do ordered early transitions add information beyond counts?
# Compare three prespecified unweighted logistic variants on unchanged fit/validation/test users: existing counts/product/calendar inputs; those inputs plus **unordered action-presence pairs**; and both plus **ordered adjacent timestamp-block transitions** from the collapsed early sequence. Presence pairs are functions of the existing counts and provide a control for co-occurrence interactions: an apparent gain from transitions need not establish an order-specific benefit.
#
# Use binary features, learned on fit users only (minimum 100 fit sessions, at most 30 features per representation). No full pre-purchase path, purchase attributes, elapsed purchase time or post-cutoff event enters these representations. Freeze the counts model's fit-CV-selected C; select each threshold on validation users, and report test AP plus required classification metrics. This is a controlled feature-addition diagnostic, not an exhaustive retuning exercise. Use 200 paired test-user bootstrap resamples for ΔAP versus counts and for transitions versus the unordered-interaction control; intervals exclude model-fitting and shard-sampling uncertainty.

# %%
sequence_scores = {'Counts': test_scores['Logistic']}
sequence_rows = [dict(variant='Counts', **metrics(test.target,sequence_scores['Counts'],thresholds['Logistic']))]
sequence_vocabulary = []
for variant, include_order in [('Counts + unordered pairs',False),('Counts + unordered pairs + transitions',True)]:
    model = make_model(LogisticRegression(C=models['Logistic']['model'].C,max_iter=2000,random_state=SEED))
    extras = [('pairs', CountVectorizer(tokenizer=str.split,token_pattern=None,binary=True,
                                       min_df=100,max_features=30), 'presence_pairs')]
    if include_order:
        extras.append(('order', CountVectorizer(tokenizer=str.split,token_pattern=None,binary=True,
                       ngram_range=(2,2),min_df=100,max_features=30), 'early_sequence'))
    model['prep'].transformers.extend(extras)
    inputs = FEATURES + ['presence_pairs','early_sequence']
    model.fit(fit[inputs],fit.target)
    cutoff = select_threshold(validation.target, model.predict_proba(validation[inputs])[:,1])
    scores = model.predict_proba(test[inputs])[:,1]
    sequence_scores[variant] = scores
    sequence_rows.append(dict(variant=variant,**metrics(test.target,scores,cutoff)))
    if include_order:
        for name, _, column in extras:
            encoder = model['prep'].named_transformers_[name]
            frequency = np.asarray(encoder.transform(fit[column]).sum(axis=0)).ravel()
            sequence_vocabulary.extend(dict(representation=name,feature=feature,fit_sessions=int(n))
                for feature,n in zip(encoder.get_feature_names_out(),frequency))
sequence_metrics = table(pd.DataFrame(sequence_rows), 'early_sequence_model_metrics',
    ['variant','average_precision','accuracy','precision','recall','f1','tp','fp','alerts'])
table(pd.DataFrame(sequence_vocabulary), 'early_sequence_fit_vocabulary')
sequence_predictions = test[KEY + ['target']].copy()
for name,scores in sequence_scores.items(): sequence_predictions[name] = scores
sequence_predictions.to_csv(OUT/'early_sequence_test_predictions.csv',index=False)
users, index = np.unique(test.user_id.to_numpy(),return_inverse=True)
y = test.target.to_numpy()
rng = np.random.default_rng(SEED)
contrasts = [('Pairs vs counts','Counts + unordered pairs','Counts'),
             ('Transitions + pairs vs counts','Counts + unordered pairs + transitions','Counts'),
             ('Transitions beyond pairs','Counts + unordered pairs + transitions','Counts + unordered pairs')]
resampled = {name:[] for name,_,_ in contrasts}
for repeat in range(200):
    weights = rng.multinomial(len(users),np.full(len(users),1/len(users)))[index]
    if np.dot(weights,y) == 0: continue
    ap = {name:average_precision_score(y,scores,sample_weight=weights) for name,scores in sequence_scores.items()}
    for name,new,reference in contrasts: resampled[name].append(ap[new]-ap[reference])
point = sequence_metrics.set_index('variant').average_precision
sequence_differences = table(pd.DataFrame([dict(comparison=name,delta_ap=point[new]-point[reference],
    low=np.quantile(resampled[name],.025),high=np.quantile(resampled[name],.975))
    for name,new,reference in contrasts]), 'early_sequence_paired_differences')
sequence_metrics.plot.barh(x='variant',y='average_precision',legend=False,figsize=(10,4))
plt.xlabel('Test average precision; identical users, labels and logistic C')
finish('early_sequence_predictive_value')
order_difference = sequence_differences.loc[sequence_differences.comparison.eq('Transitions beyond pairs')].iloc[0]
interpretation = ('The interval includes zero: incremental order-specific ranking value is not established.'
    if order_difference.low <= 0 <= order_difference.high else
    'This conditional interval excludes zero; the feature effect remains dependent on this fitted model and sample.')
display(Markdown(f"**Analysis and conclusion.** Adding transitions beyond unordered pairs changes AP by "
    f"{order_difference.delta_ap:.4f}, with paired user-bootstrap interval "
    f"[{order_difference.low:.4f}, {order_difference.high:.4f}]. " + interpretation +
    ' Raw early-path conversion differences alone are not evidence that sequence features improve prediction.'))

# %% [markdown]
# ## RQ1 Which early factors are associated with later purchase?
# Interpret the same unweighted Logistic Regression selected above; no second explanatory model is fitted. Conditional odds contrasts hold the other measured predictors fixed. Numeric coefficients are standardized, so convert them back to raw-unit changes. Regularized coefficients are model-dependent associations, not causal effects or significance tests.

# %%
association = models['Logistic']
prep = association['prep']
coef = pd.Series(association['model'].coef_[0], index=prep.get_feature_names_out())
scales = pd.Series(prep.named_transformers_['num']['scale'].scale_,
                   index=prep.named_transformers_['num'].get_feature_names_out(NUMERIC))
contrasts = [('One additional checkout', 'checkouts', 1),
             ('One additional cart addition', 'carts', 1),
             ('60 additional early active seconds', 'active_seconds', 60),
             ('Mean viewed price $10 to $20', 'log_mean_view_price', np.log1p(20)-np.log1p(10))]
factors = table(pd.DataFrame([dict(change=label, conditional_odds_ratio=np.exp(coef[feature]*delta/scales[feature]))
    for label,feature,delta in contrasts]), 'conditional_odds')
encoder = prep.named_transformers_['cat']
table(pd.DataFrame({'variable':CATEGORICAL,'reference':[str(c[0]) for c in encoder.categories_]}), 'category_references')
pd.DataFrame({'feature':coef.index,'coefficient':coef.values}).to_csv(OUT/'all_coefficients.csv', index=False)

# %%
odds = factors.set_index('change').conditional_odds_ratio
display(Markdown(f"**Analysis and conclusion.** One additional early checkout has conditional odds multiplier "
    f"{odds['One additional checkout']:.2f}; an additional cart action, {odds['One additional cart addition']:.2f}; "
    f"60 more active seconds, {odds['60 additional early active seconds']:.2f}. "
    f"Increasing mean viewed price from $10 to $20 has multiplier {odds['Mean viewed price $10 to $20']:.2f}. "
    'These are conditional odds multipliers, not probability multipliers. Correlated actions and linear-logit assumptions limit interpretation.'))

# %% [markdown]
# ## RQ2 Do category differences remain after controlling for other factors?
# Compare observed test rates with standardized predictions from the same logistic model: assign each category to the same test covariates and average predicted probabilities. Show categories with ≥10 fit purchases in the graph; retain all categories in the table. Standardization may extrapolate to uncommon combinations. Observed-rate binomial intervals do not account for repeated-user dependence.

# %%
category_rows = []
for category in sorted(fit.category.unique()):
    scenario = test[FEATURES].copy()
    scenario['category'] = category
    support = fit.loc[fit.category.eq(category)]
    category_rows.append(dict(category=category, train_sessions=len(support),
        train_purchases=int(support.target.sum()),
        adjusted_rate=association.predict_proba(scenario)[:,1].mean()))
category_comparison = rate_table(test,'category').merge(pd.DataFrame(category_rows),on='category',how='left')
category_comparison['sparse_training_support'] = category_comparison.train_purchases.fillna(0).lt(10)
table(category_comparison, 'category_comparison')
shown = category_comparison.loc[~category_comparison.sparse_training_support].sort_values('adjusted_rate')
if len(shown):
    y = np.arange(len(shown))
    plt.errorbar(10000*shown.rate,y,xerr=10000*np.array([shown.rate-shown.low,shown.high-shown.rate]),
                 fmt='o',label='Observed test rate; binomial interval')
    plt.scatter(10000*shown.adjusted_rate,y,label='Model-standardized rate',color='tab:orange',marker='D',zorder=3)
    plt.yticks(y,shown.category)
    plt.xlabel('Purchase sessions per 10,000 eligible sessions')
    plt.legend(fontsize=8)
    finish('category_adjustment')

# %%
supported = category_comparison.loc[~category_comparison.sparse_training_support].sort_values('adjusted_rate')
if len(supported) >= 2:
    low, high = supported.iloc[0], supported.iloc[-1]
    display(Markdown(f"**Analysis and conclusion.** Model-standardized rates among displayed categories range "
        f"from {10000*low.adjusted_rate:.1f} per 10,000 ({low.category}) to "
        f"{10000*high.adjusted_rate:.1f} ({high.category}). Differences remain in the fitted model; "
        'this is not a significance test or evidence that category causes purchase.'))

# %% [markdown]
# ## RQ4 Can early activity identify behavioral groups?
# Fit K-means to log-transformed, standardized early behavior, without purchase labels. Select k=2…5 by fit-sample silhouette, refit on all fit behavior and assign held-out sessions to frozen centroids. Cluster IDs have no fixed meaning; interpret their profiles. Stability across seeds is not established.

# %%
cluster_prep = Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
zfit = cluster_prep.fit_transform(np.log1p(fit[BEHAVIOR]))
ztest = cluster_prep.transform(np.log1p(test[BEHAVIOR]))
rng = np.random.default_rng(SEED)
subset = rng.choice(len(fit),size=min(15000,len(fit)),replace=False)
cluster_selection = []
for k in [2,3,4,5]:
    candidate = KMeans(n_clusters=k,n_init=10,random_state=SEED).fit(zfit[subset])
    score = silhouette_score(zfit[subset],candidate.labels_,sample_size=min(2000,len(subset)),random_state=SEED)
    cluster_selection.append(dict(k=k,silhouette=score))
cluster_selection = table(pd.DataFrame(cluster_selection),'cluster_selection')
best_k = int(cluster_selection.sort_values(['silhouette','k'],ascending=[False,True]).iloc[0].k)
cluster_model = KMeans(n_clusters=best_k,n_init=10,random_state=SEED).fit(zfit)
cluster_test = test.assign(cluster=cluster_model.predict(ztest))
profile = rate_table(cluster_test,'cluster').merge(
    cluster_test.groupby('cluster')[BEHAVIOR].mean().reset_index(),on='cluster')
table(profile,'cluster_profiles')
plt.bar(profile.cluster.astype(str),100*profile.rate)
plt.ylabel('Held-out later-purchase rate (%)')
plt.xlabel('Cluster ID; interpret using behavior means above')
finish('cluster_purchase_rates')

# %%
highest = profile.loc[profile.rate.idxmax()]
display(Markdown(f"**Analysis and conclusion.** {best_k} groups were selected from early behavior. "
    f"Cluster {int(highest.cluster)} has the highest observed test purchase rate: "
    f"{int(highest.purchases)}/{int(highest.sessions)} ({100*highest.rate:.2f}%). "
    'The behavior means define the groups; observed outcome differences do not prove stable or causal customer types.'))

# %% [markdown]
# ## Robustness Which feature groups contribute to predictive ranking?
# Delete checkout, checkout+cart, all behavior, product attributes or calendar variables. Refit each variant on the same fit sessions using the primary logistic model's selected C, held fixed; choose each threshold on validation users. This isolates feature deletion from retuning.
#
# For ΔAP, use 200 paired test-user bootstrap resamples, keeping each user's sessions together. Intervals condition on fitted models and one split; they exclude fitting and shard-sampling uncertainty. These test variants are diagnostics, not a new model-selection contest.

# %%
logistic_C = models['Logistic']['model'].C

def fit_logistic_variant(parts, features=FEATURES):
    model = make_model(LogisticRegression(C=logistic_C,max_iter=2000,random_state=SEED),features)
    model.fit(parts['fit'][features],parts['fit'].target)
    threshold = select_threshold(parts['validation'].target,
                                 model.predict_proba(parts['validation'][features])[:,1])
    score = model.predict_proba(parts['test'][features])[:,1]
    return model,score,threshold

# %%
ablation_rows, ablation_scores = [], {}
for variant,dropped in ABLATIONS.items():
    features = [f for f in FEATURES if f not in dropped]
    model,score,threshold = fit_logistic_variant(parts,features)
    ablation_scores[variant] = score
    ablation_rows.append(dict(variant=variant,dropped=', '.join(dropped),
                              **metrics(test.target,score,threshold)))
# User-level weights preserve within-user dependence without materializing resampled rows.
users, user_index = np.unique(test.user_id.to_numpy(),return_inverse=True)
y = test.target.to_numpy()
rng = np.random.default_rng(SEED)
deltas = {name:[] for name in ablation_scores}
for repeat in range(200):
    weights = rng.multinomial(len(users),np.full(len(users),1/len(users)))[user_index]
    if np.dot(weights,y) == 0: continue
    full_ap = average_precision_score(y,ablation_scores['all_features'],sample_weight=weights)
    for name,score in ablation_scores.items():
        deltas[name].append(average_precision_score(y,score,sample_weight=weights)-full_ap)
ablation = pd.DataFrame(ablation_rows)
reference = ablation.loc[ablation.variant.eq('all_features'),'average_precision'].iloc[0]
ablation['delta_ap'] = ablation.average_precision-reference
ablation['delta_ap_low'] = [np.quantile(deltas[n],.025) for n in ablation.variant]
ablation['delta_ap_high'] = [np.quantile(deltas[n],.975) for n in ablation.variant]
table(ablation,'ablation', ['variant','average_precision','delta_ap','delta_ap_low','delta_ap_high','precision','recall','f1'])
shown = ablation.sort_values('average_precision')
plt.barh(shown.variant,shown.average_precision)
plt.xlabel('Test average precision; fixed LR and same cohort')
finish('ablation')

# %%
checkout_result = ablation.loc[ablation.variant.eq('without_checkout')].iloc[0]
product_result = ablation.loc[ablation.variant.eq('without_product')].iloc[0]
product_interpretation = ('The product-deletion interval includes zero, so its contribution is inconclusive.'
    if product_result.delta_ap_low <= 0 <= product_result.delta_ap_high
    else 'The product-deletion difference is conditional on this fixed model and test sample.')
display(Markdown(f"**Analysis and conclusion.** Removing checkout changes AP by {checkout_result.delta_ap:.4f}, "
    f"with paired user-bootstrap interval [{checkout_result.delta_ap_low:.4f}, {checkout_result.delta_ap_high:.4f}]. "
    + product_interpretation + ' Deletion measures predictive dependence, not causal contribution.'))

# %% [markdown]
# ## Robustness Does the amount of observed early behavior change performance?
# Compare 2-, 5- and 10-minute features using identical sessions with no purchase through minute 10, fixed >10-minute purchase labels and unchanged user partitions. Use the primary logistic C, held fixed. This is an information comparison conditional on no purchase through minute 10, not an operational two-minute risk estimate or the primary five-minute task.

# %%
common = windows[600].loc[~windows[600].early_purchase].copy()
window_rows = []
for seconds in WINDOWS:
    aligned = windows[seconds].loc[common.index].copy()
    aligned['target'] = common.target  # fixed labels: purchases after minute 10
    aligned = aligned.reset_index()
    window_parts = {name:aligned.loc[aligned.user_id.isin(users)].copy() for name,users in user_sets.items()}
    check_splits(window_parts)
    model,score,threshold = fit_logistic_variant(window_parts)
    if seconds == WINDOWS[0]:
        reference_keys = window_parts['test'][KEY+['target']].reset_index(drop=True)
    pd.testing.assert_frame_equal(reference_keys,window_parts['test'][KEY+['target']].reset_index(drop=True))
    window_rows.append(dict(minutes=seconds/60, **metrics(window_parts['test'].target,score,threshold)))
window_results = table(pd.DataFrame(window_rows),'window_robustness')
plt.plot(window_results.minutes,window_results.average_precision,marker='o')
plt.xticks([2,5,10]); plt.xlabel('Feature observation window (minutes)')
plt.ylabel('AP for fixed purchases after minute 10')
finish('window_robustness')

# %%
window_summary = ', '.join(f"{row.minutes:g} min: AP {row.average_precision:.4f}" for _,row in window_results.iterrows())
display(Markdown('**Analysis and conclusion.** ' + window_summary +
    f". This common test population contains {int(window_results.purchases.iloc[0])} purchases. "
    'The small positive count limits comparisons, and these AP values are not directly comparable with the primary task.'))

# %% [markdown]
# ## Robustness Do results carry into a later month or a longer-activity population?
# Train prespecified C=1 logistic and depth-3 tree models on July/August fit users, choose thresholds on separate historical validation users, and test September users absent from all July/August eligible sessions. Remove month; no September data select temporal-model parameters.
#
# Also evaluate primary-model scores on test sessions with recorded activity after minute five. This retrospectively conditioned subgroup diagnoses sensitivity to short-session negatives; eventual duration is never a predictor.

# %%
boundary = pd.Timestamp('2023-09-01',tz='UTC')
past = cohort.loc[cohort.end.lt(boundary)].copy()
future = cohort.loc[cohort.start.ge(boundary) & ~cohort.user_id.isin(past.user_id)].copy()
splitter = GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED)
tr,va = next(splitter.split(past,groups=past.user_id))
temporal = {'fit':past.iloc[tr].copy(),'validation':past.iloc[va].copy(),'test':future}
check_splits(temporal)
assert past.end.max() < future.start.min()
features = [f for f in FEATURES if f != 'month']
temporal_rows = []
for name,estimator in [('Logistic',LogisticRegression(C=1,max_iter=2000,random_state=SEED)),
                       ('Tree',DecisionTreeClassifier(max_depth=3,min_samples_leaf=100,random_state=SEED))]:
    model = make_model(estimator,features)
    model.fit(temporal['fit'][features],temporal['fit'].target)
    cutoff = select_threshold(temporal['validation'].target,
                             model.predict_proba(temporal['validation'][features])[:,1])
    score = model.predict_proba(future[features])[:,1]
    temporal_rows.append(dict(model=name,**metrics(future.target,score,cutoff)))
table(pd.DataFrame([dict(split=k,sessions=len(v),users=v.user_id.nunique(),purchases=int(v.target.sum()))
                    for k,v in temporal.items()]),'temporal_split')
temporal_results = table(pd.DataFrame(temporal_rows),'temporal_metrics')
ongoing = test.duration_minutes.gt(5).to_numpy()
length_rows = []
for label,mask in [('All eligible',np.ones(len(test),dtype=bool)),('Recorded activity after minute 5',ongoing)]:
    for name,score in test_scores.items():
        if mask.any(): length_rows.append(dict(population=label,model=name,
            **metrics(test.target.to_numpy()[mask],score[mask],thresholds[name])))
table(pd.DataFrame(length_rows),'observation_length_sensitivity')

# %%
temporal_summary = ', '.join(f"{row.model}: AP {row.average_precision:.4f}" for _,row in temporal_results.iterrows())
display(Markdown('**Analysis and conclusion.** September results are ' + temporal_summary +
    f" ({len(future):,} sessions, {int(future.target.sum())} purchases). "
    'Temporal validation uses a different population and prespecified models. The activity-length table shows how performance depends on observation length; neither check establishes deployment readiness.'))

# %% [markdown]
# ## Overall conclusions and limitations
# The analyses distinguish full-session descriptions from prediction conditional on no purchase in the first five minutes. Early behavior provides predictive information; conditional factor estimates, category comparisons and outcome differences across behavioral groups remain observational.
#
# Purchase paths add descriptive context across all purchasers; early-path conversion and feature-addition tests retain non-purchasers and a common time origin. Simultaneous actions remain unordered, compressed paths omit repeated-state multiplicity, and purchased-item attributes are descriptive only.
#
# Results depend on one sampled shard per month, UTC calendar labels, variable session follow-up, exact-record deduplication and conservative monthly-boundary exclusions. Few purchases limit model comparisons. Category standardization can extrapolate; bootstrap intervals omit fitting and shard uncertainty; cluster stability, timezone sensitivity and additional shards remain untested. No result here establishes the causal benefit of a marketing intervention.
#
# **References:** [MerRec dataset and license](https://huggingface.co/datasets/mercari-us/merrec), [dataset paper](https://doi.org/10.1145/3690624.3709394). File revisions/checksums are in `data/manifest.json`.
