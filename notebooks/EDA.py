from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).resolve().parent.parent / 'data'
MODELS = DATA.parent / 'models'
VAL_DAY = 4
ID_COLS = ['search_id', 'item_id']
CAT_COLS = ['category', 'location_id']
TEXT_COLS = ['query', 'title']
NUM_COLS = ['price', 'pctr', 'item_age_days', 'user_known',
            'user_history_present', 'user_views_7d', 'user_item_views_7d',
            'user_logcat_views_7d', 'user_logcat_view_share_7d',
            'user_item_hours_since_view', 'user_logcat_hours_since_view',
            'user_logcat_median_view_price_7d', 'price_vs_user_logcat_median_7d']
EXTRA_COLS = ['tfidf', 'tfidf_char', 'query_length', 'title_length',
              'price_rank', 'pctr_rank', 'age_rank']


def data_path(name):
    path = DATA / (name + '.csv.gz')
    if not path.exists():
        path = DATA / (name + '.csv')
    return path


def read_data(name, split='all'):
    path = data_path(name)
    compression = None
    with open(path, 'rb') as file:
        if file.read(2) == b'\x1f\x8b':
            compression = 'gzip'
    types = {}
    for col in ID_COLS + CAT_COLS + TEXT_COLS:
        types[col] = 'string'
    for col in NUM_COLS:
        types[col] = 'float32'
    parts = []
    for chunk in pd.read_csv(path, compression=compression, dtype=types, keep_default_na=False, na_values=[''], chunksize=250000):
        if split == 'train':
            chunk = chunk[chunk['day'] < VAL_DAY]
        elif split == 'val':
            chunk = chunk[chunk['day'] == VAL_DAY]
        if not chunk.empty:
            parts.append(chunk)
    if not parts:
        raise ValueError(f'Нет данных: {name}, {split}')
    return pd.concat(parts, ignore_index=True)


def clean_text(text):
    text = text.fillna('')
    text = text.str.lower()
    text = text.str.replace('ё', 'е', regex=False)
    return text.str.replace('[скрыто]', ' ', regex=False)


def fit_tfidf(train):
    sample = train.sample(n=min(50000, len(train)), random_state=42)
    queries = clean_text(sample['query'])
    titles = clean_text(sample['title'])
    corpus = pd.concat([queries, titles])
    word = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2,
                           dtype=np.float32, sublinear_tf=True, token_pattern=r'(?u)\b\w+\b')
    char = TfidfVectorizer(analyzer='char_wb', max_features=20000, ngram_range=(3, 5),
                           min_df=2, dtype=np.float32, sublinear_tf=True)
    vectorizers = {}
    for name, vectorizer in [('tfidf', word), ('tfidf_char', char)]:
        try:
            vectorizer.fit(corpus)
            vectorizers[name] = vectorizer
        except ValueError as error:
            if 'empty vocabulary' not in str(error) and 'After pruning' not in str(error):
                raise
            vectorizers[name] = None
    return vectorizers


def text_similarity(queries, titles, vectorizer):
    similarity = np.zeros(len(queries), dtype=np.float32)
    if vectorizer is None:
        return similarity
    for start in range(0, len(queries), 10000):
        end = start + 10000
        query = vectorizer.transform(queries.iloc[start:end])
        title = vectorizer.transform(titles.iloc[start:end])
        scores = query.multiply(title)
        scores = scores.sum(axis=1)
        similarity[start:end] = np.asarray(scores).ravel()
    return similarity


def preprocess(df, vectorizers):
    for col in CAT_COLS:
        df[col] = df[col].fillna('missing').astype(str)
    for col in NUM_COLS:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    queries = clean_text(df['query'])
    titles = clean_text(df['title'])
    df['query_length'] = queries.str.len().astype('float32')
    df['title_length'] = titles.str.len().astype('float32')
    for name, vectorizer in vectorizers.items():
        df[name] = text_similarity(queries, titles, vectorizer)
    groups = df.groupby('search_id', sort=False)
    df['price_rank'] = groups['price'].rank(pct=True).astype('float32')
    df['pctr_rank'] = groups['pctr'].rank(pct=True).astype('float32')
    df['age_rank'] = groups['item_age_days'].rank(pct=True).astype('float32')
    return df.drop(columns=TEXT_COLS + ['day'], errors='ignore')
