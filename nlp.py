import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import SVC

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

# Dividir os dados em conjuntos de treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Vetorizar os textos usando TF-IDF
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Treinar um modelo de regressão logística
model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train_vec, y_train)

# Fazer previsões no conjunto de teste
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f'Acurácia: {accuracy}')
print('Relatório de Classificação:')
print(report)

# Treinar um modelo SVM como alternativa
svm_model = SVC(kernel='linear', C=1.0)
svm_model.fit(X_train_vec, y_train)
y_svm_pred = svm_model.predict(X_test_vec)

print(f'Acurácia SVM: {accuracy_score(y_test, y_svm_pred)}')
print('Relatório de Classificação (SVM):')
print(report)

# Salvar o modelo e o vetorizer para uso futuro
import joblib

joblib.dump(model, 'modelo_sentimento.joblib')
joblib.dump(svm_model, 'modelo_svm.joblib')
joblib.dump(vectorizer, 'vetorizer_sentimento.joblib')