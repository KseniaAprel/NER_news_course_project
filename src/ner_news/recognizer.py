from functools import lru_cache
from natasha import Segmenter, NewsEmbedding, NewsNERTagger, Doc

@lru_cache(maxsize=1)
def _components():
    segmenter = Segmenter()
    embedding = NewsEmbedding()
    tagger = NewsNERTagger(embedding)
    return segmenter, tagger

def recognize_entities(text: str) -> list[dict]:
    segmenter, tagger = _components()
    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_ner(tagger)
    entities = []
    for span in doc.spans:
        if span.type not in {"PER", "ORG", "LOC"}:
            continue
        if span.start is None or span.stop is None:
            continue
        entities.append({
            "start": int(span.start),
            "end": int(span.stop),
            "label": span.type,
            "text": text[span.start:span.stop],
        })
    return sorted(entities, key=lambda item: (item["start"], item["end"]))
