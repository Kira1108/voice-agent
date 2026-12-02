from functools import lru_cache
from .model import BackchannelClassifierV2
from pathlib import Path

@lru_cache(maxsize = None)
def get_classifier():
    return BackchannelClassifierV2.load(
        Path(__file__).parent / "model.joblib"
    )

def is_backchannel_ngram(
    text: str
    ) -> bool:
    """Classifiy whether the given text is a back-channel transcription.
    Only use then assistant is busy with `thinking` or `speaking`.
    """
    return bool(get_classifier().predict([text])[0] == 1)