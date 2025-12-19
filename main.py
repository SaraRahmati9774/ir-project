from Indexer import Indexer
from TFIDFScorer import TFIDFScorer
from QueryProcessor import QueryProcessor

if __name__ == "__main__":
    # Step 1: Build index
    indexer = Indexer("documents")
    indexer.load_documents()
    indexer.build_index()

    # printing inverted index
    print("------")
    print("Inverted Index:")
    for term, posting_list in indexer.inverted_index.items():
        print(f"{term}: {posting_list}")

    # Step 2: Compute TF-IDF
    scorer = TFIDFScorer(indexer)
    scorer.compute_tf_idf()

    print("------")
    print("TF-IDF Vectors:")
    for doc_name, vector in scorer.doc_tfidf.items():
        print(f"{doc_name}: {vector}")

    # Step 3: Query processing
    qp = QueryProcessor(scorer)
    query = input("Enter your query: ")
    qp.search(query)
