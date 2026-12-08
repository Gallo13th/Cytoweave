"""Observation-scale panel benchmark; forecast uses early controls only."""
from hashlib import sha256
import json
from math import exp, isfinite, log2
from statistics import median

import numpy as np
from scipy.stats import spearmanr, wasserstein_distance

from .retrospective import ObservationSeries, train_candidates

METHODS = ('candidate', 'persistence', 'continuation')
CLASSES = ('down', 'flat', 'up')
BAND = log2(1.5)


def direction(x):
    return 'down' if x < -BAND else 'up' if x > BAND else 'flat'


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def center(values):
    good = [x for x in values if isinstance(x,(int,float)) and not isinstance(x,bool) and isfinite(x) and x > 0]
    return (median(good) if len(good)>=2 else None), len(good)


def forecast(early):
    forecasts, excluded = [], []
    for r in early['rows']:
        key = r['id']
        if r['level'] != 'Level 1 ID' or not r['name']:
            excluded.append({'id':key,'name':r['name'],'reason':r['level'] or 'missing_id'}); continue
        a,na = center(r['six']); b,nb = center(r['day'])
        if a is None or b is None:
            excluded.append({'id':key,'name':r['name'],'reason':'insufficient_positive_training_values'}); continue
        train = train_candidates([ObservationSeries(key,(6.,24.),(a,b))]).to_dict()['analytes'][0]
        retained = {c['shape_name']:a*exp(c['log_slope_per_h']*32) for c in train['candidates'] if c['feasible']}
        pred = {'candidate':median(retained.values()) if retained else None, 'persistence':b,'continuation':b*(b/a)**(14/18)}
        folds = {k:log2(v/b) if v is not None else None for k,v in pred.items()}
        forecasts.append({'id':key,'name':r['name'],'early_medians':[a,b],'n_train':[na,nb], 'candidate_outcome':train['outcome'],'retained_38':retained,'peak_area':pred,'log2fc':folds,'direction':{k:direction(v) if v is not None else 'abstain' for k,v in folds.items()},'candidate_direction_ambiguous':len({direction(log2(v/b)) for v in retained.values()})>1})
    if len({r['id'] for r in early['rows']}) != len(early['rows']): raise ValueError('Duplicate source row')
    body={'protocol':'control-panel/v1','source':early['source'],'early_digest':digest(early),'input_rows':len(early['rows']),'excluded':excluded,'forecasts':forecasts}
    return {**body,'prediction_digest':digest(body)}


def summarize(rows, method):
    scored=[r for r in rows if r['actual_log2fc'] is not None]; sub=[r for r in scored if r['log2fc'][method] is not None]
    confusion={a:{b:0 for b in (*CLASSES,'abstain')} for a in CLASSES}
    for r in scored: confusion[direction(r['actual_log2fc'])][r['direction'][method]]+=1
    hits=sum(confusion[k][k] for k in CLASSES)
    result={'eligible_for_scoring':len(scored),'n_predicted':len(sub),'hits':hits,'confusion':confusion,'coverage':len(sub)/len(scored) if scored else None,'accuracy_including_abstentions':hits/len(scored) if scored else None,'conditional_accuracy':hits/len(sub) if sub else None}
    if not sub: return result
    y=[r['actual_log2fc'] for r in sub]; p=[r['log2fc'][method] for r in sub]
    def dist(v): return {'class_fractions':{k:sum(direction(x)==k for x in v)/len(v) for k in CLASSES},'q1_median_q3':np.quantile(v,[.25,.5,.75]).tolist()}
    return {**result,'median_abs_log2_error':float(np.median(np.abs(np.subtract(y,p)))),'spearman':float(spearmanr(y,p).statistic) if len(set(y))>1 and len(set(p))>1 else None,'wasserstein_log2':float(wasserstein_distance(y,p)), 'observed':dist(y),'predicted':dist(p)}


def score(lock, late):
    if lock['prediction_digest']!=digest({k:v for k,v in lock.items() if k!='prediction_digest'}) or lock['source']!=late['source']: raise ValueError('Prediction or source digest mismatch')
    rows=[]
    for r in lock['forecasts']:
        c,n=center(late['rows'].get(r['id'],[])); rows.append({**r,'n_holdout':n,'observed_38':c,'actual_log2fc':log2(c/r['early_medians'][1]) if c is not None else None})
    return {'prediction_digest':lock['prediction_digest'],'holdout_digest':digest(late),'rows':rows,'all':{m:summarize(rows,m) for m in METHODS},'common':{m:summarize([r for r in rows if r['log2fc']['candidate'] is not None],m) for m in METHODS}}
