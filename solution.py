# ============================================
# AIML Recruitment Test - Rahul Supekar
# ============================================


# ================================
# Scenario 1: Data Validation
# ================================
data = [{"name": "Alice", "age": 30}, {"name": "Bob", "age": "25"}]

def validate_data(data):
    invalid_entries = []
    
    for entry in data:
        if type(entry.get("age")) != int:
            invalid_entries.append(entry)
    
    return invalid_entries

print("Scenario 1 Output:", validate_data(data))


# ================================
# Scenario 2: Logging Decorator
# ================================
import time

def log_execution_time(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(func.__name__, "took", round(end - start, 5), "seconds")
        return result
    return wrapper

@log_execution_time
def calculate_sum(n):
    total = 0
    for i in range(1, n + 1):
        total += i
    return total

print("Scenario 2 Output:", calculate_sum(100))


# ================================
# Scenario 3: Missing Values
# ================================
import pandas as pd

def handle_missing_values(df):
    skewness = df["income"].skew()
    
    if abs(skewness) < 0.5:
        df["income"].fillna(df["income"].median(), inplace=True)
    else:
        df["income"].fillna(df["income"].mode()[0], inplace=True)
    
    return df


# ================================
# Scenario 4: Text Preprocessing
# ================================
import re

def preprocess_text(df, column):
    def clean_text(text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.split()
    
    df[column] = df[column].apply(clean_text)
    return df


# ================================
# Scenario 5: Hyperparameter Tuning
# ================================
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

def tune_model(X_train, y_train):
    param_grid = {
        "max_depth": [3, 5, 7],
        "n_estimators": [50, 100]
    }
    
    model = RandomForestClassifier()
    grid = GridSearchCV(model, param_grid, cv=5)
    grid.fit(X_train, y_train)
    
    return grid.best_params_


# ================================
# Scenario 6: Custom Metric
# ================================
def weighted_accuracy(y_true, y_pred):
    weights = {0: 1, 1: 2}
    
    correct = 0
    total = 0
    
    for yt, yp in zip(y_true, y_pred):
        w = weights[yt]
        if yt == yp:
            correct += w
        total += w
    
    return correct / total


# ================================
# Scenario 7: Image Augmentation
# ================================
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=20,
    horizontal_flip=True,
    zoom_range=0.2
)


# ================================
# Scenario 8: EarlyStopping
# ================================
from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)


# ================================
# Scenario 9: Gemini JSON Response
# ================================
import json
import google.generativeai as genai

genai.configure(api_key="YOUR_API_KEY")  # replace with your key

def get_python_benefits():
    model = genai.GenerativeModel("gemini-pro")
    
    prompt = "List 3 benefits of Python for data science in JSON format"
    response = model.generate_content(prompt)
    
    text = response.text.strip()
    text = text.replace("```json", "").replace("```", "").strip()
    
    try:
        return json.loads(text)
    except:
        return {"error": "Invalid JSON", "raw_output": text}

# print(get_python_benefits())  

# ================================
# Scenario 10: Summarization
# ================================
def summarize_article(article_text):
    prompt = f"Summarize the following news article in exactly 2 sentences:\n{article_text}"
    
    summary = "This is a sample summary sentence one. This is sentence two. Extra sentence."
    
    words = summary.split()
    
    if len(words) > 50:
        sentences = summary.split('.')
        final_summary = ""
        word_count = 0
        
        for s in sentences:
            if s.strip() == "":
                continue
                
            sentence_words = s.strip().split()
            
            if word_count + len(sentence_words) <= 50:
                final_summary += s.strip() + ". "
                word_count += len(sentence_words)
            else:
                break
        
        return final_summary.strip()
    
    return summary