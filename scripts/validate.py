"""Targeted checks for the five-minute boundary and leakage safeguards."""
import unittest
import pandas as pd
import numpy as np
from prepare_data import make_sessions
from analysis import FEATURES


class WindowChecks(unittest.TestCase):
    def events(self, actions):
        start = pd.Timestamp('2023-07-04 12:00', tz='UTC')
        return pd.DataFrame([{'user_id':1,'session_id':'s','sequence_id':str(i//2),
            'stime':start+pd.Timedelta(seconds=seconds),'event_id':event,'item_id':i+1,
            'price':float(price),'c0_name':'Women','item_condition_name':'Good'}
            for i,(seconds,event,price) in enumerate(actions)])

    def test_later_events_never_enter_features(self):
        d=self.events([(0,'item_view',10),(300,'item_like',20),(301,'buy_comp',99999)])
        s=make_sessions(d).iloc[0]
        self.assertEqual(s.target,1)
        self.assertEqual(s.purchases,0)
        self.assertEqual(s.early_events,2)
        self.assertEqual(s.mean_view_price,10)
        self.assertFalse(s.early_purchase)
        # Changing later behavior cannot change model features.
        d.loc[2,['price','c0_name','event_id']]=[.01,'Electronics','item_view']
        changed=make_sessions(d).iloc[0]
        for feature in FEATURES:
            self.assertEqual(s[feature],changed[feature],feature)

    def test_purchase_at_cutoff_is_excluded(self):
        s=make_sessions(self.events([(0,'item_view',10),(300,'buy_comp',10)])).iloc[0]
        self.assertTrue(s.early_purchase)
        self.assertEqual(s.target,0)

    def test_short_session_is_retained_as_observed_nonpurchase(self):
        s=make_sessions(self.events([(0,'item_view',10)])).iloc[0]
        self.assertEqual(s.target,0)
        self.assertEqual(s.active_seconds,0)

    def test_no_view_price_stays_missing(self):
        s=make_sessions(self.events([(0,'item_like',12),(301,'buy_comp',12)])).iloc[0]
        self.assertTrue(np.isnan(s.mean_view_price))
        self.assertEqual(s.category,'Women')
        self.assertEqual(s.target,1)

    def test_feature_allowlist_excludes_future_and_identifiers(self):
        self.assertTrue(set(FEATURES).isdisjoint({'target','purchases','total_events','duration_minutes','any_purchase','user_id','session_id','sequence_length','end'}))


if __name__=='__main__':
    unittest.main()
