"""Check actual notebook path helpers without running the full analysis."""
from pathlib import Path
import nbformat
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
namespace={}
notebook=nbformat.read(ROOT/'CS381_Explainable_Customer_Purchase_Behavior.ipynb',as_version=4)
for cell in notebook.cells:
    if cell.cell_type=='code' and 'definitions' in cell.metadata.get('tags',[]):
        exec(compile(cell.source,'<notebook definitions>','exec'),namespace)
make_sessions=namespace['make_sessions']
paths=namespace['purchase_path_inputs']
features=namespace['FEATURES']

def events(actions):
    origin=pd.Timestamp('2023-07-04 12:00',tz='UTC')
    return pd.DataFrame([dict(user_id=1,session_id='s',stime=origin+pd.Timedelta(seconds=t),
        event_id=event,item_id=item,price=price,c0_name=category,item_condition_name='Good')
        for t,event,item,price,category in actions])

def row(t,event,category='Women',item=1,price=10.):return (t,event,item,price,category)

e=events([row(0,'item_view'),row(1,'item_view'),row(2,'item_like'),row(2,'item_add_to_cart_tap'),
          row(200,'buy_start'),row(301,'buy_comp'),row(301,'item_like'),row(500,'buy_comp'),row(601,'item_view')])
b,early=paths(e,make_sessions(e))
assert len(b)==1 and b.sequence.iloc[0]=='view cart+like checkout'
assert b.mixed_timestamp.iloc[0] and b.other_action_at_purchase_time.iloc[0]
assert b.prepurchase_events.iloc[0]==5
assert early.early_sequence.iloc[0]=='view cart+like checkout'
# The original row order cannot invent an order inside a tied timestamp.
b2,p2=paths(e.sample(frac=1,random_state=42),make_sessions(e))
pd.testing.assert_frame_equal(b,b2)
pd.testing.assert_frame_equal(early,p2)
changed=e.copy()
changed.loc[changed.stime.gt(changed.stime.min()+pd.Timedelta(seconds=300)),['event_id','price','c0_name']]=['item_view',99999.,'FutureOnly']
_,changed_early=paths(changed,make_sessions(changed))
pd.testing.assert_frame_equal(early,changed_early)
# Empty strictly preceding prefix, simultaneous purchased items, and zero elapsed time.
instant=events([row(0,'buy_comp','Women',1,10.),row(0,'buy_comp','Beauty',2,30.),row(0,'item_view')])
ib,_=paths(instant,make_sessions(instant))
assert ib.sequence.iloc[0]=='' and ib.decision_minutes.iloc[0]==0
assert ib.purchased_category.iloc[0]=='Multiple labels at first purchase'
assert ib.purchased_price.iloc[0]==20 and ib.purchased_items_at_first_time.iloc[0]==2
# Same counts/time/products but different order => same baseline X, distinct sequence.
a=events([row(0,'item_view'),row(1,'item_like'),row(2,'item_view'),row(3,'item_add_to_cart_tap'),row(400,'buy_comp')])
c=events([row(0,'item_view'),row(1,'item_add_to_cart_tap'),row(2,'item_view'),row(3,'item_like'),row(400,'buy_comp')])
pd.testing.assert_frame_equal(make_sessions(a)[features],make_sessions(c)[features])
_,pa=paths(a,make_sessions(a));_,pc=paths(c,make_sessions(c))
assert pa.presence_pairs.iloc[0]==pc.presence_pairs.iloc[0]
assert pa.early_sequence.iloc[0]!=pc.early_sequence.iloc[0]
negative=events([row(0,'item_view'),row(30,'item_like')])
nb,ne=paths(negative,make_sessions(negative))
assert nb.empty and len(ne)==1 and 'purchase' not in ne.early_sequence.iloc[0]
print('PASS: strict purchase prefix, timestamp-tie invariance, run compression, first-purchase unit, future-event isolation, simultaneous purchases, order/count contrast, non-purchase retention')

# Vocabulary is fitted on training strings; unseen test transitions stay unrepresented.
CountVectorizer=namespace['CountVectorizer']
encoder=CountVectorizer(tokenizer=str.split,token_pattern=None,ngram_range=(2,2),binary=True,min_df=2)
encoder.fit(['view like','view like'])
assert set(encoder.vocabulary_)=={'view like'}
assert encoder.transform(['view checkout']).sum()==0
print('PASS: training-only vocabulary and unseen-transition handling')
