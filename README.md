# NLP Sentiment Analysis – IMDb Movie Reviews

This project is a personal learning initiative aimed at understanding how computers can analyze and interpret sentiment in text, specifically **movie reviews from the IMDb dataset**.

The system currently performs the following steps:

1. **Data Loading and Preprocessing**  
   - Reads IMDb movie reviews from `.txt` files  
   - Labels reviews as **positive (1)** or **negative (0)**  
   - Organizes the data into a Pandas DataFrame

2. **Feature Extraction**  
   - Uses **TF-IDF vectorization** to convert text into numerical features  
   - Considers unigrams and bigrams (`ngram_range=(1,2)`)  
   - Limits features to 5,000 most relevant terms

3. **Model Training and Evaluation**  
   - Trains a **Logistic Regression** model on the training set  
   - Evaluates performance on the test set using **accuracy** and **classification report**  

4. **Model Saving**  
   - Saves the trained model and TF-IDF vectorizer using **joblib** for future predictions

---

## Project Purpose

- Serve as a **learning tool** to practice NLP, machine learning, and Python programming  
- Demonstrate a **complete sentiment analysis pipeline** from raw data to a trained model

---

> Project status: **Initial phase completed** (data preprocessing, model training, evaluation, and saving)
