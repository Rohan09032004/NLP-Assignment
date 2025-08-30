import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from collections import Counter, defaultdict
import re

# Sample corpus (replace with your own news corpus)
corpus = """
The economy is growing fast. The stock market is up. Investors are optimistic about the future.
Unemployment is down and consumer confidence is rising. The government is planning new infrastructure projects.
"""

def get_word_types(text):
    # Tokenize and get distinct words
    words = re.findall(r'\b\w+\b', text.lower())
    return sorted(set(words))

def build_cooccurrence_matrix(text, window_size=4):
    words = re.findall(r'\b\w+\b', text.lower())
    vocab = sorted(set(words))
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    matrix = np.zeros((len(vocab), len(vocab)), dtype=np.int32)
    for i, word in enumerate(words):
        center_idx = word_to_idx[word]
        # window before and after
        start = max(i - window_size, 0)
        end = min(i + window_size + 1, len(words))
        for j in range(start, end):
            if i == j:
                continue
            context_word = words[j]
            context_idx = word_to_idx[context_word]
            matrix[center_idx, context_idx] += 1
    return matrix, vocab

def reduce_dimensionality(matrix, k=2):
    pca = PCA(n_components=k)
    return pca.fit_transform(matrix)

def plot_embeddings(embeddings, labels):
    plt.figure(figsize=(10, 8))
    x = embeddings[:, 0]
    y = embeddings[:, 1]
    plt.scatter(x, y)
    for i, label in enumerate(labels):
        plt.annotate(label, (x[i], y[i]))
    plt.title('2D Word Embeddings from Co-occurrence Matrix')
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.grid(True)
    plt.savefig("embeddings.png")  # Save the plot as an image file
    plt.show()

if __name__ == "__main__":
    # b. Distinct words
    word_types = get_word_types(corpus)
    print("Distinct words:", word_types)
    # c. Co-occurrence matrix
    matrix, vocab = build_cooccurrence_matrix(corpus, window_size=4)
    print("Co-occurrence matrix shape:", matrix.shape)
    # d. Dimensionality reduction
    embeddings = reduce_dimensionality(matrix, k=2)
    # e. Plot 2D vectors
    plot_embeddings(embeddings, vocab)
