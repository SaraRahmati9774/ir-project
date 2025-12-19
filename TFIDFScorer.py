import math

class TFIDFScorer:
    def __init__(self, indexer):
        self.indexer = indexer
        self.doc_tf = {}
        self.idf = {}
        self.doc_tfidf = {}

    def compute_tf_idf(self):
        total_docs = len(self.indexer.documents)

        # Compute TF
        for doc_name, text in self.indexer.documents.items():
            tokens = self.indexer.tokenize(text)
            self.doc_tf[doc_name] = self.compute_tf(tokens)

        # Compute IDF
        self.idf = self.compute_idf(self.indexer.inverted_index, total_docs)

        # Compute TF-IDF vectors
        for doc_name, tf in self.doc_tf.items():
            self.doc_tfidf[doc_name] = self.compute_tfidf(tf, self.idf)

    @staticmethod
    def compute_tf(tokens):
        tf = {}
        total_terms = len(tokens)
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        for token in tf:
            tf[token] /= total_terms
        return tf

    @staticmethod
    def compute_idf(inverted_index, total_docs):
        idf = {}
        for term, posting_list in inverted_index.items():
            df = len(posting_list)
            idf[term] = math.log(total_docs / (1 + df))
        return idf

    @staticmethod
    def compute_tfidf(tf, idf):
        tfidf = {}
        for term, val in tf.items():
            tfidf[term] = val * idf.get(term, 0.0)
        return tfidf
