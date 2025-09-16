import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Definir o caminho para o conjunto de dados
dataset_path = 'dataset/aclImdb_v1/aclImdb'

# Inicializar listas para armazenar reviews e rótulos
reviews = []
sentiments = []

# Carregar os dados do conjunto de dados de resenhas de filmes
for subset in ['train', 'test']:
    for sentiment in ['pos', 'neg']:
        path = os.path.join(dataset_path, subset, sentiment)
        for filename in os.listdir(path):
            if filename.endswith('.txt'):
                with open(os.path.join(path, filename), 'r', encoding='utf-8') as file:
                    reviews.append(file.read())
                    sentiments.append(1 if sentiment == 'pos' else 0)

# Carregar o conjunto de dados de resenhas de filmes
df = pd.DataFrame({'review': reviews, 'sentiment': sentiments})

# Pré-processar os dados
X = df["review"]
y = df["sentiment"]