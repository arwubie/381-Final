"""Fit an explanatory LR directly from the SQL model_input view.
SQL constructs the analysis table; Python supplies the statistical model.
Run after build_sql_purchase_database.py. Outputs do not replace old models.
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_recall_curve,accuracy_score,precision_score,recall_score,f1_score,average_precision_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/sql_pipeline'
with sqlite3.connect(f'file:{OUT / "purchase_analysis.sqlite"}?mode=ro',uri=True) as con:
    df=pd.read_sql_query('SELECT * FROM model_input ORDER BY user_id, session_id',con)
# Sorting here follows the source session table; use the identical seed and user grouping.
split=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
dev_i,test_i=next(split.split(df,groups=df.user_id))
dev,test=df.iloc[dev_i].copy(),df.iloc[test_i].copy()
fit_i,val_i=next(split.split(dev,groups=dev.user_id))
fit,val=dev.iloc[fit_i].copy(),dev.iloc[val_i].copy()
for a,b in [(fit,val),(fit,test),(val,test)]:
    assert set(a.user_id).isdisjoint(b.user_id)
for part in [fit,val,test]:
    assert part.target.nunique()==2
numeric=['views','likes','carts','offers','checkouts','unique_items','active_seconds',
         'log_mean_view_price','price_missing_share','holiday','hour']
categorical=['category','condition','month','weekday']
features=numeric+categorical
prep=ColumnTransformer([
    ('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
                     ('scale',StandardScaler())]),numeric),
    ('cat',OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False),categorical)
],verbose_feature_names_out=False)
model=Pipeline([('prep',prep),('model',LogisticRegression(C=1,max_iter=2000,random_state=42))])
with threadpool_limits(limits=2):
    model.fit(fit[features],fit.target)
    p,r,t=precision_recall_curve(val.target,model.predict_proba(val[features])[:,1])
    den=4*p[:-1]+r[:-1]
    f2=np.divide(5*p[:-1]*r[:-1],den,out=np.zeros_like(den),where=den>0)
    cutoff=float(pd.DataFrame({'threshold':t,'f2':f2}).sort_values(['f2','threshold'],ascending=False).iloc[0].threshold)
    scores=model.predict_proba(test[features])[:,1]
    report=[]
    for policy,threshold in [('default',.5),('validation_F2',cutoff)]:
        pred=scores>=threshold
        report.append(dict(policy=policy,threshold=threshold,sessions=len(test),purchases=int(test.target.sum()),
            alerts=int(pred.sum()),purchases_found=int(test.target.to_numpy()[pred].sum()),
            accuracy=accuracy_score(test.target,pred),precision=precision_score(test.target,pred,zero_division=0),
            recall=recall_score(test.target,pred,zero_division=0),f1=f1_score(test.target,pred,zero_division=0),
            average_precision=average_precision_score(test.target,scores)))
    metrics=pd.DataFrame(report)
    metrics.to_csv(OUT/'sql_model_test_metrics.csv',index=False)
    # Give every category the SAME test-session mix of the other measured features.
    rows=[]
    for category in sorted(fit.category.unique()):
        scenario=test[features].copy()
        scenario['category']=category
        observed=test.loc[test.category.eq(category)]
        train_category=fit.loc[fit.category.eq(category)]
        rows.append(dict(category=category,test_sessions=len(observed),test_purchases=int(observed.target.sum()),
            observed_test_rate=observed.target.mean(),
            standardized_model_rate=model.predict_proba(scenario)[:,1].mean(),
            fit_sessions=len(train_category),fit_purchases=int(train_category.target.sum())))
    pd.DataFrame(rows).to_csv(OUT/'controlled_category_test.csv',index=False)
    coef=pd.DataFrame({'feature':model['prep'].get_feature_names_out(),'coefficient':model['model'].coef_[0]})
    coef.to_csv(OUT/'sql_logistic_coefficients.csv',index=False)
    refs=pd.DataFrame({'variable':categorical,'reference':[c[0] for c in model['prep'].named_transformers_['cat'].categories_]})
    refs.to_csv(OUT/'sql_categorical_references.csv',index=False)
print(metrics.to_string(index=False))
print('SQL -> model complete. Adjusted rates are model-based associations, not causal effects.')
