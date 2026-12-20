"""Words that tie speech to gestures. Lower case, punctuation stripped."""
from __future__ import annotations

# Words that point at something: paired with a pointing gesture they make a reference.
DEICTIC = {"this", "these", "that", "those", "here", "there", "look", "see", "notice"}

# Ordinal words and the number they stand for: paired with a finger count, an enumeration.
ORDINALS = {
    "first": 1, "firstly": 1, "second": 2, "secondly": 2, "third": 3, "thirdly": 3,
    "fourth": 4, "fourthly": 4, "fifth": 5, "fifthly": 5,
}

# Phrases that mark something as important. Tuples are matched as consecutive words.
EMPHASIS = [
    ("important",), ("importantly",), ("remember",), ("crucial",), ("key", "point"),
    ("exam",), ("note", "that"), ("pay", "attention"), ("dont", "forget"), ("do", "not", "forget"),
    ("never", "forget"), ("must", "know"), ("careful",), ("common", "mistake"),
]

# Words skipped when reading the item after an ordinal ("first, the conduction").
ITEM_STOPWORDS = {"and", "the", "a", "an", "is", "we", "have", "of", "to", "then", "comes", "one",
                  "there", "its", "it", "s", "way", "by", "through", "via", "so", "um", "uh"}
