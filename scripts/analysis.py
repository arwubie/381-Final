"""Course-based EDA, five-minute prediction, and behavioral clustering."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.dummy import DummyClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score, confusion_matrix, silhouette_score,
    PrecisionRecallDisplay)
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
SEED = 42
NUMERIC = ['views', 'likes', 'carts', 'offers', 'checkouts', 'unique_items',
           'active_seconds', 'log_mean_view_price', 'price_missing_share', 'holiday', 'hour']
CATEGORICAL = ['category', 'condition', 'month', 'weekday']
FEATURES = NUMERIC + CATEGORICAL
BEHAVIOR = ['views', 'likes', 'carts', 'offers', 'checkouts', 'unique_items', 'active_seconds']


def save_table(frame, name):
    frame.to_csv(OUT / (name + '.csv'), index=False)
    return frame


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / (name + '.png'), dpi=160, bbox_inches='tight')
    plt.close()


def rate_table(frame, column, target='target'):
    t = frame.groupby(column, observed=True)[target].agg(['size', 'sum', 'mean']).reset_index()
    t = t.rename(columns={'size':'sessions', 'sum':'purchases', 'mean':'purchase_rate'})
    # Wilson intervals describe binomial sampling uncertainty only; repeated
    # users and shard sampling mean these are not population confidence bands.
    n, rate, z = t.sessions, t.purchase_rate, 1.96
    center = (rate + z*z/(2*n)) / (1+z*z/n)
    half = z*np.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / (1+z*z/n)
    t['wilson_low'] = center-half
    t['wilson_high'] = center+half
    return t


def preprocess(categories=CATEGORICAL):
    return ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True)),
                          ('scale', StandardScaler())]), NUMERIC),
        ('cat', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False), categories)
    ], verbose_feature_names_out=False)


def descriptive(s):
    """Full-session descriptions are separate from the prediction cohort."""
    sns.set_theme(style='whitegrid', palette='deep')
    save_table(rate_table(s, 'month', 'any_purchase'), 'monthly_overview')
    daily = rate_table(s, 'date', 'any_purchase')
    save_table(daily, 'daily_purchase_rates')
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    dates = pd.to_datetime(daily.date)
    axes[0].plot(dates, daily.sessions, lw=1.4)
    axes[0].set_ylabel('Observed sessions')
    axes[1].plot(dates, daily.purchase_rate * 100, lw=1.4)
    axes[1].set_ylabel('Sessions with purchase (%)')
    for ax in axes:
        for day in ['2023-07-04', '2023-09-04']:
            ax.axvline(pd.Timestamp(day), color='tomato', ls='--', alpha=.8)
    fig.suptitle('Daily shopping patterns in the sampled shards (UTC)')
    save_plot('daily_trends')
    # Nested, ordered, session-level stages. Items can differ between stages.
    viewed = s.first_views.notna()
    cart_after_view = viewed & s.first_carts.ge(s.first_views)
    # first purchase can precede cart, so use existence of final purchase time
    # only for sessions whose FIRST purchase follows cart (conservative path).
    purchase_after_cart = cart_after_view & s.first_purchases.gt(s.first_carts)
    funnel = pd.DataFrame({'stage':['Any session', 'Recorded view', 'View then cart', 'View then cart then purchase'],
                          'sessions':[len(s), int(viewed.sum()), int(cart_after_view.sum()), int(purchase_after_cart.sum())]})
    funnel['share_of_all_sessions'] = funnel.sessions / len(s)
    save_table(funnel, 'ordered_session_funnel')
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(funnel.stage[::-1], funnel.sessions[::-1], color='#3c718e')
    ax.set_xlabel('Sessions'); ax.set_title('Ordered session engagement path (items may differ)')
    save_plot('funnel')
    # Any cart session and first-purchase-after-cart; no claim of item abandonment.
    cart = s.first_carts.notna()
    save_table(pd.DataFrame({'measure':['sessions_with_cart','first_purchase_after_first_cart','no_recorded_purchase_in_cart_session'],
        'sessions':[int(cart.sum()),int((cart & s.first_purchases.gt(s.first_carts)).sum()),int((cart & s.any_purchase.eq(0)).sum())]}), 'cart_followup')
    for col in ['holiday', 'holiday_window']:
        t = rate_table(s, ['month', col], 'any_purchase')
        save_table(t, col + '_comparison')
    behavior = s.groupby(['month', 'holiday'])[BEHAVIOR].mean().reset_index()
    save_table(behavior, 'holiday_early_behavior')
    eligible = s[~s.early_purchase]
    save_table(rate_table(eligible, 'category'), 'category_raw_rates')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(eligible.mean_view_price.dropna().clip(upper=300), bins=40, ax=axes[0])
    axes[0].set_xlabel('Mean early viewed price (USD; display capped at 300)')
    sns.histplot(eligible.active_seconds, bins=30, ax=axes[1])
    axes[1].set_xlabel('Active span during first five minutes (seconds)')
    save_plot('feature_distributions')


def fit_models(s):
    df = s[~s.early_purchase].copy().reset_index(drop=True)
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(df, df.target, groups=df.user_id))
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    assert set(train.user_id).isdisjoint(set(test.user_id))
    assert train.target.nunique() == test.target.nunique() == 2
    X, y = train[FEATURES], train.target
    Xt, yt = test[FEATURES], test.target
    cv = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(X, y, groups=train.user_id))
    for a,b in cv:
        assert set(train.iloc[a].user_id).isdisjoint(set(train.iloc[b].user_id))
        assert y.iloc[a].nunique() == y.iloc[b].nunique() == 2
    split = pd.concat([train.assign(split='train'), test.assign(split='test')])
    save_table(split[['user_id','session_id','split']], 'split_membership')
    save_table(split.groupby('split').agg(sessions=('target','size'),users=('user_id','nunique'),purchases=('target','sum'),purchase_rate=('target','mean')).reset_index(), 'split_summary')
    models = {
      'Logistic regression': (LogisticRegression(max_iter=1500, random_state=SEED),
                             {'model__C':[.1, 1], 'model__class_weight':[None, 'balanced']}),
      'Decision tree': (DecisionTreeClassifier(random_state=SEED),
                        {'model__max_depth':[3, 6], 'model__min_samples_leaf':[20, 100], 'model__class_weight':[None, 'balanced']})}
    fitted = {}
    results, parameters = [], {}
    baseline = DummyClassifier(strategy='most_frequent').fit(X, y)
    fitted['Majority baseline'] = baseline
    for name, (model, grid) in models.items():
        print('Tuning', name, flush=True)
        pipeline = Pipeline([('preprocess', preprocess()), ('model', model)])
        search = GridSearchCV(pipeline, grid, scoring={'f1':'f1', 'ap':'average_precision'}, refit='f1', cv=cv, n_jobs=1)
        search.fit(X, y)
        fitted[name] = search.best_estimator_
        parameters[name] = {'params':search.best_params_, 'cv_f1':float(search.best_score_)}
        cvtable = pd.DataFrame(search.cv_results_)
        cvtable['params'] = cvtable.params.astype(str)
        save_table(cvtable[['params','mean_test_f1','std_test_f1','mean_test_ap','rank_test_f1']], 'cv_' + ('logistic' if name.startswith('Logistic') else 'tree'))
    predictions = test[KEY_COLS + ['target']].copy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, (name, model) in zip(axes, fitted.items()):
        pred = model.predict(Xt)
        prob = model.predict_proba(Xt)[:,1]
        row = {'model':name,'accuracy':accuracy_score(yt,pred),'precision':precision_score(yt,pred,zero_division=0),
               'recall':recall_score(yt,pred,zero_division=0),'f1':f1_score(yt,pred,zero_division=0),
               'average_precision':average_precision_score(yt,prob),'roc_auc':roc_auc_score(yt,prob)}
        results.append(row)
        predictions[name + '_score'] = prob
        predictions[name + '_prediction'] = pred
        sns.heatmap(confusion_matrix(yt,pred,labels=[0,1]), annot=True, fmt='d', cbar=False, ax=ax, cmap='Blues')
        ax.set(title=name, xlabel='Predicted', ylabel='Observed')
    save_plot('confusion_matrices')
    save_table(pd.DataFrame(results), 'model_metrics')
    save_table(predictions, 'test_predictions')
    fig,ax = plt.subplots(figsize=(7,4))
    for name in models:
        PrecisionRecallDisplay.from_estimator(fitted[name],Xt,yt,ax=ax,name=name)
    ax.axhline(yt.mean(),color='gray',ls='--',label='Test prevalence')
    ax.legend(); save_plot('precision_recall')
    tree = fitted['Decision tree']
    fig,ax = plt.subplots(figsize=(19,8))
    plot_tree(tree['model'], feature_names=tree['preprocess'].get_feature_names_out(),class_names=['No later purchase','Later purchase'],max_depth=2,filled=True,rounded=True,ax=ax,fontsize=8)
    save_plot('decision_tree_top_levels')
    # An unweighted logistic regression gives descriptive conditional odds.
    # Weighted classification scores should not be interpreted as purchase risks.
    association = Pipeline([('preprocess',preprocess()),('model',LogisticRegression(C=1,max_iter=1500,random_state=SEED))]).fit(X,y)
    coef = pd.DataFrame({'feature':association['preprocess'].get_feature_names_out(),
                         'coefficient':association['model'].coef_[0]})
    coef['odds_ratio'] = np.exp(coef.coefficient)
    coef['unit'] = np.where(coef.feature.isin(NUMERIC) | coef.feature.str.startswith('missingindicator_'), 'one training standard deviation', 'indicator versus reference category')
    encoder = association['preprocess'].named_transformers_['cat']
    save_table(pd.DataFrame({'variable':CATEGORICAL, 'reference':[str(c[0]) for c in encoder.categories_]}), 'categorical_references')
    numeric_pipeline = association['preprocess'].named_transformers_['num']
    save_table(pd.DataFrame({'feature':numeric_pipeline.get_feature_names_out(NUMERIC), 'training_mean':numeric_pipeline['scale'].mean_, 'training_sd':numeric_pipeline['scale'].scale_}), 'numeric_scaling')
    coef['absolute_coefficient'] = coef.coefficient.abs()
    save_table(coef.sort_values('absolute_coefficient',ascending=False), 'logistic_associations')
    adjusted=[]
    for category in sorted(train.category.unique()):
        scenario = Xt.copy(); scenario['category'] = category
        adjusted.append({'category':category,'adjusted_predicted_rate':association.predict_proba(scenario)[:,1].mean(),
                         'train_sessions':int(train.category.eq(category).sum()),
                         'train_purchases':int(train.loc[train.category.eq(category),'target'].sum())})
    save_table(pd.DataFrame(adjusted), 'category_adjusted_rates')
    # Display raw and model-adjusted category rates with explicit denominators.
    raw = rate_table(test,'category')
    comp = raw.merge(pd.DataFrame(adjusted),on='category')
    save_table(comp,'category_comparison')
    plotted = comp[comp.train_purchases.ge(5)].sort_values('purchase_rate')
    fig,ax = plt.subplots(figsize=(9,5))
    yy=np.arange(len(plotted))
    ax.scatter(plotted.purchase_rate*100,yy,label='Observed test rate')
    ax.scatter(plotted.adjusted_predicted_rate*100,yy,label='Standardized unweighted logistic prediction')
    ax.set_yticks(yy,plotted.category); ax.set_xlabel('Later purchase (%)');ax.legend(fontsize=8)
    save_plot('category_adjustment')
    (OUT/'model_selection.json').write_text(json.dumps(parameters,indent=2))
    return train,test,fitted


KEY_COLS = ['user_id','session_id']


def cluster_sessions(train,test):
    # No purchase outcomes, product category or holiday labels enter clustering.
    prep = Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    ztrain=prep.fit_transform(np.log1p(train[BEHAVIOR]))
    ztest=prep.transform(np.log1p(test[BEHAVIOR]))
    rng=np.random.default_rng(SEED)
    subset=rng.choice(len(train),size=min(15000,len(train)),replace=False)
    scores=[]; candidates={}
    for k in [2,3,4,5]:
        km=KMeans(n_clusters=k,n_init=10,random_state=SEED).fit(ztrain[subset])
        score=silhouette_score(ztrain[subset],km.labels_,sample_size=min(2000,len(subset)),random_state=SEED)
        scores.append({'k':k,'silhouette':score,'inertia':km.inertia_});candidates[k]=km
    best=max(scores,key=lambda x:x['silhouette'])['k']
    km=candidates[best]
    save_table(pd.DataFrame(scores),'cluster_selection')
    combined=pd.concat([train.assign(split='train',cluster=km.predict(ztrain)),test.assign(split='test',cluster=km.predict(ztest))])
    profile=combined.groupby(['split','cluster']).agg(sessions=('target','size'),purchases=('target','sum'),purchase_rate=('target','mean'),**{c:(c,'mean') for c in BEHAVIOR}).reset_index()
    save_table(profile,'cluster_profiles')
    save_table(combined[KEY_COLS+['split','cluster','target']], 'session_clusters')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot([r['k'] for r in scores],[r['silhouette'] for r in scores],marker='o')
    axes[0].set(xlabel='Number of clusters',ylabel='Silhouette score',title='Selection uses training behavior only')
    t=profile[profile.split.eq('test')]
    axes[1].bar(t.cluster.astype(str),t.purchase_rate*100)
    axes[1].set(xlabel='Behavioral cluster',ylabel='Test later purchase (%)',title='Held-out cluster purchase rates')
    save_plot('behavioral_clusters')
    return best


def run():
    OUT.mkdir(exist_ok=True)
    s=pd.read_parquet(ROOT/'data/sessions.parquet')
    print('Descriptive analysis',flush=True);descriptive(s)
    with threadpool_limits(limits=2):
        train,test,models=fit_models(s)
        print('Clustering',flush=True);k=cluster_sessions(train,test)
    summary={'sessions':len(s),'users':s.user_id.nunique(),'eligible_sessions':int((~s.early_purchase).sum()),
             'early_purchase_sessions':int(s.early_purchase.sum()),'full_session_purchases':int(s.any_purchase.sum()),
             'later_purchases':int(s.loc[~s.early_purchase,'target'].sum()),'chosen_k':k,
             'max_duration_minutes':float(s.duration_minutes.max()),'date_min':s.date.min(),'date_max':s.date.max(),
             'test_prevalence':float(test.target.mean()),'train_prevalence':float(train.target.mean())}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    run()
