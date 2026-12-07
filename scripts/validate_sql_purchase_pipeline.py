"""Meaningful SQL boundary cases using a separate in-memory toy database."""
from pathlib import Path
import sqlite3
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
c=sqlite3.connect(':memory:')
c.executescript((ROOT/'sql/01_schema.sql').read_text())
origin=int(datetime(2023,7,4,12,tzinfo=timezone.utc).timestamp())*1000000
cases={
 0:[(0,'item_view','Sentinel')],
 1:[(0,'item_view','Women'),(301,'buy_comp','FutureOnly')],
 2:[(0,'item_view','Women'),(300,'buy_comp','Women')],
 3:[(0,'item_view','Women')],
 4:[(0,'item_like','Beauty'),(301,'buy_comp','FutureOnly')],
 5:[(0,'item_view','Beauty'),(1,'item_view','Women'),(301,'buy_comp','FutureOnly')],
 6:[(0,'item_view','Women'),(300,'buy_comp','Women'),(400,'buy_comp','Women')],
 999:[(0,'item_view','Sentinel')]}
records=[]
for user,actions in cases.items():
 for seconds,event,category in actions:
  records.append(('2023-07','toy',len(records),user,f's{user}','q',len(actions),
      origin+seconds*1000000,event,1,10.0,category,'Good'))
c.executemany('INSERT INTO raw_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',records)
c.executescript((ROOT/'sql/02_build_sessions.sql').read_text())
rows={r[0]:r[1:] for r in c.execute('SELECT user_id,early_purchase,later_purchase,category,views FROM session_features')}
assert rows[1]==(0,1,'Women',1)  # future category cannot enter features
assert rows[2][:2]==(1,0)         # exactly 300 sec is early
assert rows[3][:2]==(0,0)         # short negative stays
assert rows[4]==(0,1,'Beauty',0)  # no-view fallback
assert rows[5][2]=='Beauty'       # alphabetical mode tie
assert rows[6][:2]==(1,0)         # repeated later purchase cannot undo early eligibility
assert c.execute('SELECT COUNT(*) FROM model_input WHERE target=0').fetchone()[0]==1
assert c.execute('SELECT COUNT(*) FROM model_input WHERE target=1').fetchone()[0]==3
assert set(rows)==set(range(1,7)) # only sentinel file-edge users removed
print('PASS: cutoff, future-label invariance, short negatives, no-view fallback, mode ties, repeated purchase, retained 0/1 classes, edge users')
