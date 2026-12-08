import copy
import unittest
from cytoweave.panel_backtest import BAND, direction, forecast, score, summarize


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.early={'source':'s','rows':[{'id':str(i),'name':'same display name','level':'Level 1 ID','six':[1,1,None],'day':[x,x,x]} for i,x in enumerate((1.,4.,20.))]+[{'id':'bad','name':'bad','level':'Bad integration;Level 1 ID'}]}
        self.lock=forecast(self.early)
    def test_leakage_and_missing(self):
        early=copy.deepcopy(self.lock); r=score(self.lock,{'source':'s','rows':{'0':[2,2,None],'1':[None,-1,0],'2':[3,3,3]}})
        self.assertEqual(self.lock,early); self.assertIsNone(r['rows'][1]['observed_38']);self.assertEqual(r['all']['candidate']['eligible_for_scoring'],2); self.assertEqual(r['all']['candidate']['n_predicted'],1); self.assertEqual(r['common']['persistence']['n_predicted'],1); self.assertEqual(len(early['excluded']),1)
    def test_baselines(self):
        p=self.lock['forecasts'][1]['peak_area']; self.assertEqual(p['persistence'],4);self.assertAlmostEqual(p['continuation'],4*4**(14/18));self.assertEqual(direction(BAND),'flat');self.assertEqual(direction(-BAND),'flat')
    def test_tampered_lock_and_wrong_source(self):
        with self.assertRaises(ValueError):score(self.lock,{'source':'other','rows':{}})
        self.lock['forecasts'][0]['peak_area']['candidate']=0
        with self.assertRaises(ValueError):score(self.lock,{'source':'s','rows':{}})
    def test_training_quality_does_not_use_future(self):
        self.early['rows'][0]['six']=[None,-1,4]; l=forecast(self.early);self.assertEqual(l['excluded'][0]['reason'],'insufficient_positive_training_values');self.assertEqual(l['input_rows'],4)
    def test_distribution_and_identity_are_distinct(self):
        r=[{'actual_log2fc':a,'log2fc':{'candidate':-a},'direction':{'candidate':direction(-a)}} for a in (-1.,1.)]; s=summarize(r,'candidate');self.assertEqual(s['wasserstein_log2'],0.);self.assertEqual(s['hits'],0);self.assertAlmostEqual(s['spearman'],-1.)
