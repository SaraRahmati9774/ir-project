from bintrees import FastRBTree
from docx import Document
from PyPDF2 import PdfReader
import os
import re

class Indexer:
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.documents = {}         # {doc_name: text}
        self.inverted_index = FastRBTree()  # sorted tree for terms

    def load_documents(self):
        for filename in os.listdir(self.folder_path):
            file_path = os.path.join(self.folder_path, filename)
            if filename.endswith(".txt"):
                content = self.read_txt(file_path)
            elif filename.endswith(".docx"):
                content = self.read_docx(file_path)
            elif filename.endswith(".pdf"):
                content = self.read_pdf(file_path)
            else:
                continue
            self.documents[filename] = content

    def read_txt(self, file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    def read_docx(self, file_path):
        doc = Document(file_path)
        text = [p.text for p in doc.paragraphs]
        return " ".join(text)

    def read_pdf(self, file_path):
        reader = PdfReader(file_path)
        text = [page.extract_text() for page in reader.pages]
        return " ".join(text)

    @staticmethod
    def tokenize(text):
        text = text.lower()
        tokens = re.findall(r"[a-z]+", text)
        return tokens

    def build_index(self):
        # use FastRBTree to keep terms sorted
        for doc_name, text in self.documents.items():
            tokens = Indexer.tokenize(text)
            for token in tokens:
                try:
                    docs_set = self.inverted_index[token]
                except KeyError:
                    docs_set = set()
                docs_set.add(doc_name)
                self.inverted_index[token] = docs_set

    def get_posting_list(self, term):
        """
        Return posting list (documents) for a term.
        Returns [] if term not in index.
        """
        try:
            return self.inverted_index[term]
        except KeyError:
            return []
