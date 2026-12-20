from __future__ import annotations

DEICTIC = {"this", "these", "that", "those", "here", "there", "look", "see", "notice"}

ORDINALS = {
    "first": 1, "firstly": 1, "second": 2, "secondly": 2, "third": 3, "thirdly": 3,
    "fourth": 4, "fourthly": 4, "fifth": 5, "fifthly": 5,
}

EMPHASIS = [
    ("important",), ("importantly",), ("remember",), ("crucial",), ("key", "point"),
    ("exam",), ("note", "that"), ("pay", "attention"), ("dont", "forget"), ("do", "not", "forget"),
    ("never", "forget"), ("must", "know"), ("careful",), ("common", "mistake"),
]

ITEM_STOPWORDS = {"and", "the", "a", "an", "is", "we", "have", "of", "to", "then", "comes", "one",
                  "there", "its", "it", "s", "way", "by", "through", "via", "so", "um", "uh"}
