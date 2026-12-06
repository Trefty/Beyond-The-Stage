"""Reconstructed chronological baseline for the thesis; not the original 2025 model."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold

FEATURES = ['runningorder', 'sentimentscore']

def normalize(frame):
    frame = frame.copy()
    frame.columns = frame.columns.str.strip().str.lower()
    frame['country'] = frame['country'].str.strip().str.lower().replace({'the netherlands':'netherlands','czech republic':'czechia'})
    return frame

def load(folder, name):
    return normalize(pd.read_csv(Path(folder)/name))

def softmax(values, temperature=4.2):
    if temperature <= 0:
        raise ValueError('Temperature must be positive')
    x = np.asarray(values, dtype=float)/temperature
    e = np.exp(x-x.max())
    return e/e.sum()

def evaluate(pred, actual):
    merged = pred.merge(actual[['country','rank_real']], on='country', validate='one_to_one')
    if len(merged)<2: raise ValueError('Insufficient matching countries')
    return {'matched':len(merged), 'predicted':len(pred), 'actual':len(actual), 'mae_rank':float((merged['rank']-merged['rank_real']).abs().mean()), 'spearman':float(spearmanr(merged['rank'],merged['rank_real']).statistic)}

def run(folder):
    train = load(folder,'training_historic_2016_2021.csv')
    train = train[train.year < 2022].copy()
    order = load(folder,'Running_Order.csv').drop_duplicates(['year','country'])
    train = train.drop(columns=['runningorder']).merge(order[['year','country','runningorder']],on=['year','country'],how='left',validate='many_to_one')
    train['target'] = train.jurypoints + train.televotepoints
    train = train.dropna(subset=['target'])
    test = load(folder,'Set_cu_IsJokeEntry_2022.csv')
    test = test.merge(order.loc[order.year==2022,['country','runningorder']],on='country',how='left',validate='one_to_one')
    test = test.merge(load(folder,'reddit_sentiment_scores_2022.csv')[['country','sentimentscore']],on='country',how='left',validate='one_to_one')
    model = GridSearchCV(make_pipeline(SimpleImputer(strategy='median'),GradientBoostingRegressor(random_state=42)),{'gradientboostingregressor__n_estimators':[50,100],'gradientboostingregressor__max_depth':[2,3]},cv=GroupKFold(n_splits=3),scoring='neg_mean_absolute_error')
    model.fit(train[FEATURES],train.target,groups=train.year)
    pred = test[['country']].copy()
    pred['predicted_points'] = model.predict(test[FEATURES])
    pred['rank'] = pred.predicted_points.rank(ascending=False,method='first').astype(int)
    pred['relative_score'] = softmax(pred.predicted_points)
    actual = load(folder,'eurovision_2022_results.csv').dropna(subset=['points'])
    actual['rank_real'] = actual.points.rank(ascending=False,method='min')
    return pred.sort_values('rank'),evaluate(pred,actual)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',default='data')
    args=parser.parse_args()
    predictions,metrics=run(args.data_dir)
    print(predictions.to_string(index=False)); print(metrics)
