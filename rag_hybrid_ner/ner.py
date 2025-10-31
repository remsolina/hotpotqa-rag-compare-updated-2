import spacy
from typing import List
class NERFilter:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
    def entities(self, question: str) -> List[str]:
        doc = self.nlp(question)
        ents = [e.text for e in doc.ents if e.label_ in {"PERSON","ORG","GPE","NORP","LOC","EVENT","WORK_OF_ART"}]
        return list({e.lower() for e in ents})
