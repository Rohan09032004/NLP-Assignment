# Co-occurrence Matrix and Word Embeddings

This project demonstrates how to build count-based word embeddings using a co-occurrence matrix from a text corpus, and visualize them in 2D space. The implementation follows standard NLP techniques covered in class slides.

## Steps Implemented

**a. Plot co-occurrence word embeddings**  
Word embeddings are generated from the co-occurrence matrix and visualized in 2D using PCA and matplotlib.

**b. Distinct words (word types) extraction**  
A method extracts all unique words from the corpus using regex-based tokenization.

**c. Co-occurrence matrix construction**  
A method builds a co-occurrence matrix for a configurable window size (default 4), counting words before and after each target word.

**d. Dimensionality reduction**  
PCA is used to reduce the high-dimensional co-occurrence vectors to k-dimensional embeddings (default 2D).

**e. 2D vector plotting**  
A function plots the resulting 2D word embeddings with labels for each word.

## How to Run

1. Activate the virtual environment:
   ```powershell
   . .venv/Scripts/Activate
   ```
2. Run the script:
   ```powershell
   python cooccurrence_embeddings.py
   ```
3. The script prints the distinct words and co-occurrence matrix shape, and displays a plot of the word embeddings.

## Corpus
A small sample news corpus is included in the script. You can replace the `corpus` variable with your own text for different results.

## Dependencies
- numpy
- matplotlib
- scikit-learn

All dependencies are installed in the provided virtual environment.

## Files
- `cooccurrence_embeddings.py`: Main script implementing all required methods and visualization.
- `README.md`: This report and usage instructions.

## Author
Generated with GitHub Copilot.
