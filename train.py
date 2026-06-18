import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    'Age',
    'Income',
    'Total_spend',
    'NumWebPurchases',
    'NumStorePurchases',
    'NumWebVisitsMonth',
    'Recency',
]
SPEND_COLUMNS = [
    'MntWines',
    'MntFruits',
    'MntMeatProducts',
    'MntFishProducts',
    'MntSweetProducts',
    'MntGoldProds',
]
DEFAULT_CLUSTER_COUNT = 6


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_columns = ['Year_Birth', 'Income', 'Recency'] + SPEND_COLUMNS + [
        'NumWebPurchases', 'NumStorePurchases', 'NumWebVisitsMonth'
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns in dataset: {missing}')

    df = df.dropna(subset=required_columns)
    df['Age'] = 2026 - df['Year_Birth']
    df['Total_spend'] = df[SPEND_COLUMNS].sum(axis=1)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURE_COLUMNS].astype(float).copy()


def train_kmeans(X: np.ndarray, n_clusters: int, random_state: int) -> KMeans:
    return KMeans(
        n_clusters=n_clusters,
        init='k-means++',
        n_init=10,
        random_state=random_state,
    ).fit(X)


def save_artifacts(model: KMeans, scaler: StandardScaler, model_path: Path, scaler_path: Path) -> None:
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f'Saved model to {model_path}')
    print(f'Saved scaler to {scaler_path}')


def print_summary(df: pd.DataFrame, cluster_column: str = 'Cluster') -> None:
    summary = df.groupby(cluster_column)[FEATURE_COLUMNS].mean().round(2)
    counts = df[cluster_column].value_counts().sort_index()
    print('\nCluster counts:')
    print(counts.to_string())
    print('\nCluster centers (feature means):')
    print(summary.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description='Train customer segmentation K-Means model.')
    parser.add_argument('--data', type=Path, default=Path('customer_segmentation.csv'), help='Dataset CSV file path.')
    parser.add_argument('--clusters', type=int, default=DEFAULT_CLUSTER_COUNT, help='Number of clusters for KMeans.')
    parser.add_argument('--model-path', type=Path, default=Path('customer_segmentation_model.pkl'), help='Path to save trained KMeans model.')
    parser.add_argument('--scaler-path', type=Path, default=Path('scaler.pkl'), help='Path to save StandardScaler instance.')
    parser.add_argument('--random-state', type=int, default=42, help='Random state for reproducibility.')

    args = parser.parse_args()

    print(f'Loading data from {args.data}')
    df = load_data(args.data)
    X = build_features(df)

    print('Fitting scaler...')
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f'Training KMeans with {args.clusters} clusters...')
    model = train_kmeans(X_scaled, n_clusters=args.clusters, random_state=args.random_state)

    df['Cluster'] = model.predict(X_scaled)
    print_summary(df)

    save_artifacts(model, scaler, args.model_path, args.scaler_path)


if __name__ == '__main__':
    main()
