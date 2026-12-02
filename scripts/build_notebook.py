"""Build the submission notebook around its four research questions."""
from pathlib import Path
import io
import tokenize
import nbformat as nbf
ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    tokens = [t._replace(string='') if t.type == tokenize.COMMENT else t for t in tokens]
    cells.append(nbf.v4.new_code_cell(tokenize.untokenize(tokens).strip()))


def source(name):
    return (ROOT/'scripts'/name).read_text().split("\nif __name__")[0]


md('''# Understanding Customer Shopping Behavior in E-Commerce
**Adelyn Li (ml9007), Xingye Chen (xc2735)**

We use [MerRec](https://huggingface.co/datasets/mercari-us/merrec) shopping events from July–September 2023 to examine purchase decisions, category differences, holiday behavior, and early-session prediction. The data contain views, likes, cart additions, offers, checkout starts, completed purchases, and product attributes.

The sample uses one randomly selected shard per month with seed 42. Results describe these sampled users and events; they are not platform-wide conversion estimates. Timestamps use UTC. Data are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).''')
code('''from pathlib import Path
import os
import json
import warnings
from IPython.display import display, Image, Markdown

ROOT = Path.cwd()
if not (ROOT / 'data' / 'manifest.json').exists():
    ROOT = ROOT / 'project'
assert (ROOT / 'data' / 'manifest.json').exists()
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
warnings.filterwarnings('ignore', message='Found unknown categories.*', category=UserWarning)
warnings.filterwarnings('ignore', message="The 'generic' unit for NumPy timedelta is deprecated.*", category=DeprecationWarning)

def show_plot(name):
    display(Image(filename=str(OUT / (name + '.png'))))

def show_table(name, columns=None, decimals=3):
    table = pd.read_csv(OUT / (name + '.csv'))
    if columns is not None:
        table = table[columns]
    display(table.round(decimals))
''')
down = source('download_data.py')
code('import hashlib\nfrom urllib.request import urlopen\n\n'+down[down.index('def download():'):]+'\n\ndownload()')
md('''## Data preparation
Sessions combine all retained sequence segments for each `(user_id, session_id)`. We remove incomplete user histories at shard edges, exact duplicate records, and sessions near monthly observation boundaries. Invalid prices become missing values; missing product labels become `Unknown`.

For prediction, use only events in the **first five minutes**. Exclude sessions with a purchase during that window; predict whether a purchase is recorded afterward in the same session. Short sessions remain eligible negatives. Holiday descriptions use **all sessions**, including early purchases.''')
prep = source('prepare_data.py')
code(prep[prep.index('import hashlib'):].replace("ROOT = Path(__file__).resolve().parents[1]\n", ''))
code('''sessions = prepare()
display(pd.read_csv(OUT/'data_quality.csv')[['month', 'raw_rows', 'duplicate_rows_removed', 'retained_sessions', 'eligible_sessions']])
display(Markdown(f"**{len(sessions):,} retained sessions · {sessions.user_id.nunique():,} users · "
                 f"{sessions.any_purchase.sum():,} sessions with a purchase ({100*sessions.any_purchase.mean():.3f}%).**"))
''')
ana = source('analysis.py')
imports = ana[:ana.index('def save_table')]
code(imports[imports.index('import json'):].replace("ROOT = Path(__file__).resolve().parents[1]\n", '') + '\n\n' + ana[ana.index('def save_table'):ana.index('def descriptive')])
code(ana[ana.index('def descriptive'):ana.index('def fit_models')]+'''\n\ndescriptive(sessions)
show_plot('daily_trends')
show_plot('funnel')''')
md('''The funnel counts an ordered view → cart → first purchase within a session. Items can differ, and customers can purchase through other paths, so this is an engagement path rather than an item-abandonment estimate.''')
md('''## 1. How do holidays differ from regular days?
Compare Independence Day (July 4), Labor Day (September 4), and the two holidays combined with **all nonholiday days pooled across July–September**. Purchase rate means the percentage of sessions containing a recorded purchase. Rates compare purchase likelihood; daily averages compare recorded activity without comparing one holiday's count with three months of counts.''')
holiday = source('holiday_analysis.py')
code(holiday[holiday.index('def holiday_analysis'):holiday.index('def intuitive_factors')]+'''\n\nholiday_table, holiday_behavior = holiday_analysis(sessions)
display(holiday_table[['Period', 'Days', 'Sessions', 'Purchase sessions', 'Purchase rate (%)',
                       'Purchases per 10,000 sessions', 'Relative difference vs regular (%)']].round(3))
show_plot('holiday_pooled_comparison')
display(holiday_behavior.round(3))
show_plot('holiday_pooled_behavior')
regular = holiday_table.iloc[0]
july, september, both = [holiday_table.iloc[i] for i in [1, 2, 3]]
display(Markdown(
    f"**Answer:** Out of 10,000 sessions, about **{regular['Purchases per 10,000 sessions']:.0f}** contained a purchase on regular days, "
    f"compared with **{july['Purchases per 10,000 sessions']:.0f} on Independence Day** and "
    f"**{september['Purchases per 10,000 sessions']:.0f} on Labor Day**. "
    f"Together, the holidays had a **{abs(both['Relative difference vs regular (%)']):.1f}% lower recorded purchase rate** than regular days."))
''')
md('''Across the two holidays, **3.15%** of sessions had early cart activity, versus **3.76%** on regular days; **0.47%** had early checkout activity, versus **0.67%**.

There were only **11 Independence Day** and **6 Labor Day** purchase sessions. This comparison describes the observed dates; differences in month, weekday, and sampled customers can also explain the gap. It does not isolate a causal holiday effect. Cart and checkout charts compare activity during the same first-five-minute window.''')
md('''## 2. Which factors are associated with later purchases?
Fit logistic regression and a decision tree using early activity, viewed price, category, condition, holiday, hour, month, and weekday. Split by user (80% train, 20% test). Fit imputation, scaling, and encoding inside training folds. Select parameters with three-fold grouped cross-validation by F1; keep the test set separate.

A separate unweighted logistic regression summarizes conditional associations. The table translates its coefficients into changes in familiar units, holding other predictors fixed. Odds ratios above 1 indicate higher odds; below 1 indicate lower odds. These are model associations, not causal effects.''')
code(ana[ana.index('def fit_models'):ana.index('def cluster_sessions')]+'''\n\nwith threadpool_limits(limits=2):
    train, test, fitted_models = fit_models(sessions)
''')
code(holiday[holiday.index('def intuitive_factors'):]+'''\n\nfactors, checkout_rates = intuitive_factors(sessions)
display(factors.round(2))
display(checkout_rates[['early_checkout', 'sessions', 'purchases', 'purchase_rate_percent']].round(3))
display(Markdown("**Answer:** Early checkout activity and longer early active time are associated with higher later-purchase odds. "
                 "Higher mean viewed price is associated with lower odds. The raw checkout comparison above describes "
                 "the observed groups; the odds-ratio table controls for the other measured predictors."))
''')
md('''## 3. Do category differences remain after controlling for other factors?
Compare observed test rates with standardized logistic predictions: assign each category to the same test covariates and average predicted probabilities. This gives categories a common mix of measured behavior, prices, conditions, and timing. It can extrapolate to uncommon combinations; differences are descriptive, with no statistical-significance claim.''')
code('''category = pd.read_csv(OUT/'category_comparison.csv')
category = category[category.train_purchases.ge(10)].copy()
category['Observed purchases per 10,000 sessions'] = 10000*category.purchase_rate
category['Adjusted purchases per 10,000 sessions'] = 10000*category.adjusted_predicted_rate
display(category[['category', 'sessions', 'purchases', 'Observed purchases per 10,000 sessions',
                  'Adjusted purchases per 10,000 sessions']].round(1))
plot = category.sort_values('Adjusted purchases per 10,000 sessions')
x = np.arange(len(plot))
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(x-.18, plot['Observed purchases per 10,000 sessions'], height=.35, label='Observed test rate')
ax.barh(x+.18, plot['Adjusted purchases per 10,000 sessions'], height=.35, label='Adjusted model rate')
ax.set_yticks(x, plot.category)
ax.set_xlabel('Purchase sessions per 10,000 eligible sessions')
ax.legend()
save_plot('category_answer')
show_plot('category_answer')
display(Markdown("**Answer:** Yes, differences remain in the fitted model. For example, adjusted rates are about "
                 "**26 per 10,000 for Beauty**, **14 for Electronics**, **12 for Women**, and **9 for Toys & Collectibles**. "
                 "This does not establish that category itself causes the difference."))
''')
md('''## 4. Can early activity identify groups and predict subsequent purchases?
K-means groups sessions using early behavior only. Select 2–5 clusters by training-data silhouette score, then compare purchase rates in held-out users. Purchase outcomes do not enter cluster fitting.''')
code(ana[ana.index('def cluster_sessions'):ana.index('def run')]+'''\n\nwith threadpool_limits(limits=2):
    chosen_k = cluster_sessions(train, test)
profiles = pd.read_csv(OUT/'cluster_profiles.csv')
profiles = profiles[profiles.split.eq('test')].copy()
profiles['Behavior'] = profiles.cluster.map({0:'Browsing, likes, and cart activity', 1:'Multi-item browsing',
                                           2:'Early checkout', 3:'Offer activity', 4:'Brief browsing'})
profiles['Purchase rate (%)'] = 100*profiles.purchase_rate
display(profiles[['Behavior', 'sessions', 'purchases', 'Purchase rate (%)']].round(3))
show_plot('behavioral_clusters')
display(Markdown("**Groups:** The early-checkout group had **29 later purchases in 144 test sessions (20.1%)**. "
                 "Brief browsing had **16 in 23,136 (0.069%)**. The groups have different observed purchase rates; "
                 "the small checkout group should be validated on more data."))
''')
code('''metrics = pd.read_csv(OUT/'model_metrics.csv')
display(metrics[['model', 'accuracy', 'precision', 'recall', 'f1', 'average_precision']].round(3))
show_plot('confusion_matrices')
show_plot('precision_recall')
display(Markdown("**Prediction:** Logistic regression found **8 of 83 purchasers**; the tree found **10 of 83**. "
                 "Their F1 scores were **0.167** and **0.196**, respectively. "
                 "The majority baseline achieved **99.84% accuracy but found zero purchasers**. "
                 "Early activity helps, but both models miss most purchasers at the fixed 0.5 threshold."))
''')
md('''### Does prediction carry into a later month?
Train separate fixed-parameter models on July/August and test on September, excluding overlapping users. Omit month because September is unseen during fitting. Daily averages of unweighted logistic predictions estimate purchase rates conditional on observed early sessions; they do not forecast future traffic or total sales.''')
temp = source('temporal_evaluation.py')
code(temp[temp.index('def temporal_check'):]+'''\n\nwith threadpool_limits(limits=2):
    temporal_results = temporal_check(sessions)
show_table('temporal_metrics', ['model', 'accuracy', 'precision', 'recall', 'f1', 'average_precision'])
show_plot('temporal_trends')
trend = pd.read_csv(OUT/'temporal_daily_trend.csv')
display(Markdown(f"Observed September purchase rate: **{100*trend.purchases.sum()/trend.sessions.sum():.3f}%**; "
                 f"predicted rate: **{100*np.average(trend.predicted_rate, weights=trend.sessions):.3f}%**. "
                 f"Mean daily absolute error: **{100*trend.absolute_rate_error.mean():.3f} percentage points**. "
                 "The balanced tree trades many false positives for higher recall; daily timing remains noisy."))
''')
md('''## Conclusion and recommendations
- Test checkout assistance first: early checkout identifies a small group with high recorded purchase propensity.
- Use category differences to guide product-page experiments, rather than assuming category causes conversion.
- The two observed holidays had lower purchase rates than pooled regular days. Test holiday-specific strategies over more dates before changing campaign spending.
- Validate a lower prediction threshold against contact costs if finding more purchasers is the goal.

The sample contains only 402 eligible later purchases, so model rankings and small-group comparisons are uncertain. Histories are sampled, follow-up varies by session, and negatives mean no purchase was recorded afterward in that session. Campaign exposure, demographics, and other potential confounders are unavailable. More shards, additional holidays, and later-period validation are needed before deployment.

**References:** [MerRec dataset and license](https://huggingface.co/datasets/mercari-us/merrec); [dataset paper](https://doi.org/10.1145/3690624.3709394); [official event definitions](https://github.com/mercari/mercari-ml-merrec-pub-us/blob/main/preprocess_mtl.py). Pinned file URLs and checksums are in `data/manifest.json`.''')
nb.cells = cells
nb.metadata = {'kernelspec':{'display_name':'Python (MerRec project)', 'language':'python', 'name':'merrec-project'},
               'language_info':{'name':'python', 'file_extension':'.py'}}
nbf.write(nb, ROOT/'Customer_Purchase_Behavior.ipynb')
print('Created', len(cells), 'cells')
