"""Zero-dependency character n-gram language identification (stdlib only)."""
from .langid import (  # noqa: F401
    LangId,
    LangIdError,
    text_ngrams,
    train_langid,
)

__version__ = "1.0.0"
