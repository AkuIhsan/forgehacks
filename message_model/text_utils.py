import re

URL = re.compile(r"(https?://\S+|www\.\S+)")


def clean(text):
    """Used for BOTH training and prediction, so the two always match."""
    text = str(text).lower()
    text = URL.sub(" urltoken ", text)
    # Dataset placeholders such as [LINK] or <USERNAME> never occur in real chats
    text = re.sub(r"\[(link|tautan)[^\]]*\]", " urltoken ", text)
    text = re.sub(r"\[[^\]]*\]|<[^>]*>", " ", text)
    text = re.sub(r"\d+", "0", text)
    return re.sub(r"\s+", " ", text).strip()