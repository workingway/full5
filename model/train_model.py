from pathlib import Path
import pandas as pd
import numpy as np
import math
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# def st_rad_to_AU(st_rad):
# def estimate_a(row):
def rade_to_AU(rade):
	R_EARTH = 6.371e6
	AU = 1.495978707e11
	if pd.isna(rade):
		return np.nan
	return (rade * R_EARTH) / AU


def st_rad_to_AU(st_rad):
	R_SUN = 6.957e8
	AU = 1.495978707e11
	if pd.isna(st_rad):
		return np.nan
	return (st_rad * R_SUN) / AU


def estimate_a(row):
	AU = 1.495978707e11
	G = 6.67430e-11
	M_SUN = 1.98847e30
	# prefer pl_orbsmax
	if not pd.isna(row.get('pl_orbsmax')):
		return row['pl_orbsmax']
	if pd.isna(row.get('pl_orbper')) or pd.isna(row.get('st_mass')):
		return np.nan
	P = row['pl_orbper'] * 86400.0
	M = row['st_mass'] * M_SUN
	a_m = ((G*M*P**2)/(4*math.pi**2))**(1/3)
	return a_m / AU

def vmag_to_flux(v):
	if pd.isna(v):
		return np.nan
	return 10**(-0.4 * v)

def make_label(row, sn_threshold):
    return int(row['sn_proxy'] >= sn_threshold)

def train_and_save(data_csv, out_model, out_scores):
    df = pd.read_csv(data_csv)

    df['semi_major_AU'] = df.apply(estimate_a, axis=1)
    df['st_rad_AU'] = df['st_rad'].apply(st_rad_to_AU) if 'st_rad' in df.columns else np.nan
    df['pl_rad_AU'] = df['pl_rade'].apply(rade_to_AU) if 'pl_rade' in df.columns else np.nan
    df['transit_prob'] = (df['st_rad_AU'] + df['pl_rad_AU']) / df['semi_major_AU']
    df['transit_prob'] = df['transit_prob'].clip(0, 1).fillna(0)
    df['distance_weight'] = df['sy_dist'].apply(lambda d: 0 if pd.isna(d) or d <= 0 else 1 / (d ** 2))
    df['flux_proxy'] = df['sy_vmag'].apply(vmag_to_flux) if 'sy_vmag' in df.columns else np.nan
    df['flux_filled'] = df['flux_proxy'].fillna(df['flux_proxy'].median(skipna=True))
    df['sn_proxy'] = df['transit_prob'] * df['flux_filled'] * df['distance_weight']

    sn_threshold = np.nanpercentile(df['sn_proxy'].fillna(0), 85)
    df['label'] = df.apply(lambda r: make_label(r, sn_threshold), axis=1)

    feature_cols = [
        'pl_rade', 'pl_bmasse', 'pl_dens', 'pl_orbper', 'semi_major_AU',
        'st_teff', 'st_mass', 'st_rad', 'transit_prob', 'distance_weight',
        'flux_filled', 'sn_proxy'
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].copy()
    y = df['label'].astype(int)

    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
    ])

    print('Training model...')
    pipeline.fit(X.fillna(X.median()), y)

    df['detectability_score'] = pipeline.predict_proba(X.fillna(X.median()))[:, 1]

    out_model = Path(out_model)
    out_scores = Path(out_scores)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_scores.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving model to {out_model}")
    joblib.dump(pipeline, out_model)

    print(f"Saving scored CSV to {out_scores}")
    df.to_csv(out_scores, index=False)

    print('Done')


if __name__ == '__main__':
    base = Path(__file__).parents[1]
    data_csv = base / 'data' / 'exoplanets.csv'
    out_model = base / 'model' / 'detectability_model.pkl'
    out_scores = base / 'data' / 'exoplanet_detectability_scores.csv'
    train_and_save(data_csv, out_model, out_scores)
