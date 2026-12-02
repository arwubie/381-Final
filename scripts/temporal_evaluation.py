"""Independent, fixed-parameter July/August -> September check."""
from analysis import *


def temporal_check(s):
    df=s[~s.early_purchase].copy()
    boundary=pd.Timestamp('2023-09-01',tz='UTC')
    train=df[df.end.lt(boundary)].copy()
    test=df[df.start.ge(boundary)].copy()
    # Also keep this test user-disjoint; training users are removed from test.
    overlap=test.user_id.isin(train.user_id.unique())
    removed=int(overlap.sum())
    test=test[~overlap].copy()
    assert not len(set(train.user_id)&set(test.user_id))
    assert train.end.max()<test.start.min()
    fixed={
      'Temporal majority':DummyClassifier(strategy='most_frequent'),
      'Temporal logistic':Pipeline([('preprocess',preprocess(categories=['category','condition','weekday'])),('model',LogisticRegression(C=1,max_iter=1500,random_state=SEED))]),
      'Temporal tree':Pipeline([('preprocess',preprocess(categories=['category','condition','weekday'])),('model',DecisionTreeClassifier(max_depth=3,min_samples_leaf=100,class_weight='balanced',random_state=SEED))])}
    rows=[]
    for name,model in fixed.items():
        model.fit(train[FEATURES],train.target)
        p=model.predict_proba(test[FEATURES])[:,1];pred=model.predict(test[FEATURES])
        rows.append({'model':name,'accuracy':accuracy_score(test.target,pred),
          'precision':precision_score(test.target,pred,zero_division=0),'recall':recall_score(test.target,pred,zero_division=0),
          'f1':f1_score(test.target,pred,zero_division=0),'average_precision':average_precision_score(test.target,p),
          'roc_auc':roc_auc_score(test.target,p)})
        if name=='Temporal logistic':test['predicted_rate']=p
    save_table(pd.DataFrame(rows),'temporal_metrics')
    save_table(pd.DataFrame([{'train_sessions':len(train),'test_sessions':len(test),'train_purchases':int(train.target.sum()),
      'test_purchases':int(test.target.sum()),'test_sessions_removed_for_user_overlap':removed}]),'temporal_split')
    daily=test.groupby('date').agg(sessions=('target','size'),purchases=('target','sum'),observed_rate=('target','mean'),predicted_rate=('predicted_rate','mean')).reset_index()
    daily['absolute_rate_error']=(daily.observed_rate-daily.predicted_rate).abs()
    save_table(daily,'temporal_daily_trend')
    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(pd.to_datetime(daily.date),daily.observed_rate*100,marker='o',label='Observed')
    ax.plot(pd.to_datetime(daily.date),daily.predicted_rate*100,marker='o',label='July/August logistic prediction')
    ax.set(ylabel='Later purchase rate (%)',title='September rate estimates using a model fit on July/August')
    ax.legend();save_plot('temporal_trends')
    return rows


if __name__=='__main__':
    with threadpool_limits(limits=2):
        temporal_check(pd.read_parquet(ROOT/'data/sessions.parquet'))
