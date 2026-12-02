import math
import sys
import types
import unicodedata
from pathlib import Path

import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

class TextStructureVectorizer(TransformerMixin, BaseEstimator):
    def _records(self, texts):
        for text in texts:
            size=len(text)
            record={'length':size/10, 'log_length':math.log1p(size),
                    'has_digit':float(any(c.isdigit() for c in text)),
                    'unique_ratio':len(set(text))/max(1,size)}
            # Boundary features preserve what the utterance starts/ends with,
            # unlike bag-of-ngrams, without hardcoding any specific phrases.
            for n in range(1,5):
                if size>=n:
                    record[f'prefix_{n}={text[:n]}']=1.
                    record[f'suffix_{n}={text[-n:]}']=1.
            yield record

    def fit(self, X, y=None):
        self.vectorizer_=DictVectorizer()
        self.vectorizer_.fit(list(self._records(X)))
        return self

    def transform(self, X):
        return self.vectorizer_.transform(list(self._records(X)))

    def get_feature_names_out(self, input_features=None):
        return self.vectorizer_.get_feature_names_out()


def normalize(text: str) -> str:
    # Keep all words, including negation and discourse markers.
    text = unicodedata.normalize('NFKC', text).lower()
    return ''.join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith('P'))


class BackchannelClassifierV2:
    def __init__(self, C=1.0, structure=True, binary=False, threshold=.5, seed=42):
        self.config=dict(C=C,structure=structure,binary=binary,seed=seed)
        self.threshold=threshold
        self.estimator=Pipeline([
            ('features',FeatureUnion([
                ('char',TfidfVectorizer(analyzer='char',ngram_range=(1,4),lowercase=False,
                                       sublinear_tf=not binary,binary=binary)),
                *([('structure',TextStructureVectorizer())] if structure else []),
            ])),
            ('classifier',LogisticRegression(C=C,class_weight='balanced',max_iter=3000,random_state=seed)),
        ])

    def fit(self,texts,labels):
        self.estimator.fit([normalize(t) for t in texts],labels)
        return self

    def known(self,texts):
        char=dict(self.estimator['features'].transformer_list)['char']
        return char.transform([normalize(t) for t in texts]).getnnz(axis=1)>0

    def scores(self,texts):
        return self.estimator.predict_proba([normalize(t) for t in texts])[:,1]

    def predict(self,texts):
        return ((self.scores(texts)>=self.threshold)&self.known(texts)).astype(int)

    def save(self,path:Path):
        joblib.dump(dict(format_version=2,estimator=self.estimator,threshold=self.threshold,
                         config=self.config,labels={0:'interrupt',1:'backchannel'}),path,compress=3)

    @classmethod
    def load(cls,path:Path):
        injected=[]
        if 'bcmodel.features' not in sys.modules:
            if 'bcmodel' not in sys.modules:
                sys.modules['bcmodel']=types.ModuleType('bcmodel')
                injected.append('bcmodel')
            mod=types.ModuleType('bcmodel.features')
            mod.TextStructureVectorizer=TextStructureVectorizer
            sys.modules['bcmodel.features']=mod
            injected.append('bcmodel.features')
        try:
            bundle=joblib.load(path)
        finally:
            for name in injected:
                sys.modules.pop(name,None)
        if bundle['format_version']!=2:raise ValueError('不支持的模型版本')
        model=cls(**bundle['config'],threshold=bundle['threshold'])
        model.estimator=bundle['estimator']
        return model

