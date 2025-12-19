class QueryProcessor:
    def __init__(self, tfidf_scorer):
        self.tfidf_scorer = tfidf_scorer

    @staticmethod
    def cosine_similarity(vec1, vec2):
        dot_product = 0.0
        norm1 = 0.0
        norm2 = 0.0
        all_terms = set(vec1.keys()).union(set(vec2.keys()))
        for term in all_terms:
            v1 = vec1.get(term, 0.0)
            v2 = vec2.get(term, 0.0)
            dot_product += v1 * v2
            norm1 += v1 ** 2
            norm2 += v2 ** 2
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot_product / (norm1 ** 0.5 * norm2 ** 0.5)

    def search(self, query):
        query_tokens = self.tfidf_scorer.indexer.tokenize(query)
        query_tf = self.tfidf_scorer.compute_tf(query_tokens)
        query_tfidf = self.tfidf_scorer.compute_tfidf(query_tf, self.tfidf_scorer.idf)

        similarities = {}
        for doc_name, tfidf_vector in self.tfidf_scorer.doc_tfidf.items():
            sim = self.cosine_similarity(query_tfidf, tfidf_vector)
            if sim > 0:
                similarities[doc_name] = sim

        if not similarities:
            print("No documents found containing the query terms.")
            return

        sorted_docs = sorted(similarities.items(), key=lambda x: x[1], reverse=True)

        print("------")
        print("Query Results (sorted by relevance):")
        for i, (doc_name, _) in enumerate(sorted_docs, start=1):
            print(f"{i}. {doc_name}")
