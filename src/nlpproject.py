# %%
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# %%
!pip install -q transformers datasets accelerate scikit-learn pandas numpy tqdm

# %% [markdown]
# # 1. Data Loading
# In this section, we load the training and test datasets and perform basic checks
# to understand the structure of the data.

# %%
import pandas as pd

# %%
train_df = pd.read_parquet("train-00000-of-00001.parquet")

# %%
test_df = pd.read_parquet("/content/test-00000-of-00001.parquet")

# %% [markdown]
# # 2. Data Exploration
# In this section, we examine the dataset using shape, columns, sample records,
# label distribution, and basic statistics.

# %%
train_df.head()

# %%
test_df = pd.read_parquet("test-00000-of-00001.parquet")

# %%
# 4. Check Training Dataset Shape
#Here, we check the number of rows and columns in the training dataset.
train_df.shape

# %%
test_df.shape

# %%
train_df["label"].value_counts()

# %%
train_df.groupby("label")["text"].first()

# %%
train_df.isnull().sum()

# %%
train_df.duplicated().sum()

# %%
train_df.dtypes

# %%
test_df.isnull().sum()

# %%
test_df.duplicated().sum()

# %%
test_df.head()

# %%
test_df["label"].value_counts()

# %%
train_df["text"].str.len().describe()

# %%
train_df["text"].str.split().str.len().describe()

# %%
from collections import Counter
Counter(" ".join(train_df["text"]).lower().split()).most_common(20)

# %%
train_df["clean_text"] = train_df["text"].str.lower()

# %% [markdown]
# # 3. Text Preprocessing and Cleaning
# In this section, we clean the text by converting it to lowercase, removing
# unwanted characters, removing stopwords, and applying lemmatization.

# %%
import re

train_df["clean_text"] = train_df["clean_text"].apply(
    lambda x: re.sub(r"[^a-zA-Z0-9\s]", "", x)
)

# %%
import nltk
nltk.download("stopwords")

# %%
from nltk.corpus import stopwords
stop_words = set(stopwords.words("english"))

# %%
train_df["clean_text"] = train_df["clean_text"].apply(
    lambda x: " ".join(word for word in x.split() if word not in stop_words)
)

# %%
train_df[["text", "clean_text"]].head()

# %%
import nltk

nltk.download('wordnet')
nltk.download('omw-1.4')

# %%
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
train_df["clean_text"] = train_df["clean_text"].apply(
    lambda x: " ".join(lemmatizer.lemmatize(word) for word in x.split())
)

# %%
train_df[["text", "clean_text"]].head()

# %%
train_df["clean_text"].str.split().str.len().describe()

# %%
train_df.head()

# %%
train_df["clean_text"].head()

# %% [markdown]
# # 4. Train-Validation Split
# Here, we divide the training data into training and validation sets to train
# and evaluate the machine learning models.

# %%
from sklearn.model_selection import train_test_split
X_train, X_val, y_train, y_val = train_test_split(
    train_df["clean_text"],
    train_df["label"],
    test_size=0.2,
    random_state=42,
    stratify=train_df["label"]
)

# %%
X_train.shape, X_val.shape

# %% [markdown]
# # 5. TF-IDF Feature Extraction
# Here, we convert the cleaned text into numerical features using TF-IDF.

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(max_features=20000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

# %%
X_train_tfidf.shape, X_val_tfidf.shape

# %% [markdown]
# # 6. Model 1 – Logistic Regression
# In this section, we train and evaluate the Logistic Regression model using
# TF-IDF features.

# %%
#First traditional machine learning model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# %%
y_pred = model.predict(X_val_tfidf)

# %%
from sklearn.metrics import accuracy_score
accuracy_score(y_val, y_pred)

# %%
from sklearn.metrics import classification_report
print(classification_report(y_val, y_pred))

# %%
from sklearn.metrics import confusion_matrix
confusion_matrix(y_val, y_pred)

# %%
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_val, y_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# %%
test_df = pd.read_parquet("test-00000-of-00001.parquet")

# %%
test_df.head()

# %%
test_df["clean_text"] = test_df["text"].apply(
    lambda x: x.lower()
)

# %%
import re

test_df["clean_text"] = test_df["text"].apply(
    lambda x: re.sub(r"[^a-zA-Z\s]", "", x.lower())
)

test_df["clean_text"] = test_df["clean_text"].apply(
    lambda x: " ".join(word for word in x.split() if word not in stop_words)
)

test_df["clean_text"] = test_df["clean_text"].apply(
    lambda x: " ".join(lemmatizer.lemmatize(word) for word in x.split())
)

# %%
test_df[["text", "clean_text"]].head()

# %%
X_test_tfidf = vectorizer.transform(test_df["clean_text"])

# %%
X_test_tfidf.shape

# %%
y_test = test_df["label"]

# %%
y_pred_test = model.predict(X_test_tfidf)

# %%
from sklearn.metrics import accuracy_score
accuracy_score(y_test, y_pred_test)

# %%
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred_test))

# %%
from sklearn.metrics import confusion_matrix
cm_test = confusion_matrix(y_test, y_pred_test)
cm_test

# %%
import seaborn as sns
import matplotlib.pyplot as plt

sns.heatmap(cm_test, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Test Confusion Matrix")
plt.show()

# %%
import joblib
joblib.dump(model, "logistic_regression_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

# %%
#Test with a new sentence
new_text = ["Apple launches a new smartphone with advanced technology"]

new_text_tfidf = vectorizer.transform(new_text)
prediction = model.predict(new_text_tfidf)

prediction

# %%
model.predict_proba(new_text_tfidf)

# %%
# Store Logistic Regression test accuracy
lr_test_accuracy = accuracy_score(y_test, y_pred_test)

lr_test_accuracy

# %% [markdown]
# # 7. Model 2 – Naïve Bayes
# In this section, we train and evaluate the Multinomial Naïve Bayes model
# using the same TF-IDF features.

# %%
#Second traditional machine learning model
# Import Naïve Bayes classifier
from sklearn.naive_bayes import MultinomialNB

# Create the Naïve Bayes model
nb_model = MultinomialNB()

# Train the model using TF-IDF training data
nb_model.fit(X_train_tfidf, y_train)

# %%
# Predict the validation data using Naïve Bayes
y_pred_nb = nb_model.predict(X_val_tfidf)

# %%
# Calculate validation accuracy
accuracy_score(y_val, y_pred_nb)

# %%
# Generate classification report for Naïve Bayes
print(classification_report(y_val, y_pred_nb))

# %%
# Create confusion matrix for Naïve Bayes
cm_nb = confusion_matrix(y_val, y_pred_nb)

cm_nb

# %%
# Visualize Naïve Bayes confusion matrix
sns.heatmap(cm_nb, annot=True, fmt="d", cmap="Blues")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Naïve Bayes Confusion Matrix")
plt.show()

# %%
# Predict the test data using Naïve Bayes
y_pred_nb_test = nb_model.predict(X_test_tfidf)

# %%
# Calculate test accuracy for Naïve Bayes
nb_test_accuracy = accuracy_score(y_test, y_pred_nb_test)
nb_test_accuracy

# %%
# Classification report for Naïve Bayes on test data
print(classification_report(y_test, y_pred_nb_test))

# %%
# Create confusion matrix for Naïve Bayes test data
cm_nb_test = confusion_matrix(y_test, y_pred_nb_test)

# Display the confusion matrix
cm_nb_test

# %%
# Visualize Naïve Bayes test confusion matrix
sns.heatmap(cm_nb_test, annot=True, fmt="d", cmap="Blues")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Naïve Bayes Test Confusion Matrix")
plt.show()

# %% [markdown]
# # 8. Model 3 – Support Vector Machine (SVM)
# In this section, we train and evaluate the SVM model using the same TF-IDF
# features.

# %%
#Third traditional machine learning model
# Import Linear SVM classifier
from sklearn.svm import LinearSVC

# Create SVM model
svm_model = LinearSVC()

# Train SVM using TF-IDF training data
svm_model.fit(X_train_tfidf, y_train)

# %%
# Predict validation data using SVM
y_pred_svm = svm_model.predict(X_val_tfidf)

# Check the first few predictions
y_pred_svm[:5]

# %%
# Calculate SVM validation accuracy
svm_val_accuracy = accuracy_score(y_val, y_pred_svm)
svm_val_accuracy

# %%
# Generate classification report for SVM
print(classification_report(y_val, y_pred_svm))

# %%
# Create SVM confusion matrix
cm_svm = confusion_matrix(y_val, y_pred_svm)

# Display the matrix
cm_svm

# %%
# Visualize SVM confusion matrix
sns.heatmap(cm_svm, annot=True, fmt="d", cmap="Blues")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("SVM Validation Confusion Matrix")
plt.show()

# %%
# Predict test data using SVM
y_pred_svm_test = svm_model.predict(X_test_tfidf)

# %%
# Calculate SVM test accuracy
accuracy_score(y_test, y_pred_svm_test)

# %%
svm_test_accuracy = accuracy_score(y_test, y_pred_svm_test)

# %%
# Classification report for SVM on test data
print(classification_report(y_test, y_pred_svm_test))

# %%
# Create SVM test confusion matrix
cm_svm_test = confusion_matrix(y_test, y_pred_svm_test)

# Display the matrix
cm_svm_test

# %%
# Visualize SVM test confusion matrix
sns.heatmap(cm_svm_test, annot=True, fmt="d", cmap="Blues")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("SVM Test Confusion Matrix")
plt.show()

# %% [markdown]
# # 9. Model Comparison
# In this section, we compare Logistic Regression, Naïve Bayes, and SVM based
# on their performance and identify the best-performing model.

# %%
model_results = {
    "Logistic Regression": lr_test_accuracy,
    "Naïve Bayes": nb_test_accuracy,
    "SVM": svm_test_accuracy
}

model_results

# %%
# Create model comparison dataframe

comparison_df = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Naïve Bayes",
        "SVM"
    ],
    "Test Accuracy (%)": [
        lr_test_accuracy * 100,
        nb_test_accuracy * 100,
        svm_test_accuracy * 100
    ]
})

comparison_df

# %%
# Plot test accuracy of all three models

plt.figure(figsize=(8, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["Test Accuracy (%)"]
)

plt.xlabel("Model")
plt.ylabel("Test Accuracy (%)")
plt.title("Model Performance Comparison")

plt.ylim(85, 95)
plt.xticks(rotation=15)

plt.show()

# %%
# Find the model with the highest test accuracy
best_model = comparison_df.loc[
    comparison_df["Test Accuracy (%)"].idxmax()
]

# Display the best-performing model
best_model

# %%
# Save model comparison results to a CSV file
comparison_df.to_csv("model_comparison.csv", index=False)

# %% [markdown]
# # 10. RoBERTa Fine-Tuning
# 
# In this section, we use the RoBERTa transformer model for text classification.
# The cleaned text is tokenized using the RoBERTa tokenizer, and the model is
# fine-tuned on our news classification dataset.
# 
# # Improved RoBERTa Fine-Tuning
# 
# In this section, RoBERTa is fine-tuned for news headline classification.
# 
# Two training experiments are performed using:
# 1. 25,000 training samples
# 2. 80,000 training samples
# 
# Both experiments use 3 epochs and the same validation and test datasets.
# This helps us study the effect of training data size on RoBERTa performance.

# %%
# Import libraries and check GPU

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm.auto import tqdm

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# Load RoBERTa tokenizer
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

# %%
# Prepare original text for RoBERTa

X_train_rb, X_val_rb, y_train_rb, y_val_rb = train_test_split(
    train_df["text"],
    train_df["label"],
    test_size=0.2,
    random_state=42,
    stratify=train_df["label"]
)

# Create 25K and 80K training subsets
X_25k, _, y_25k, _ = train_test_split(
    X_train_rb, y_train_rb,
    train_size=25000,
    random_state=42,
    stratify=y_train_rb
)

X_80k, _, y_80k, _ = train_test_split(
    X_train_rb, y_train_rb,
    train_size=80000,
    random_state=42,
    stratify=y_train_rb
)

print("25K:", len(X_25k))
print("80K:", len(X_80k))
print("Validation:", len(X_val_rb))
print("Test:", len(test_df))

# %%
# Create custom dataset

class NewsDataset(Dataset):

    def __init__(self, texts, labels):
        self.texts = texts.tolist()
        self.labels = labels.tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        encoding = tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        item = {k: v.squeeze(0) for k, v in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx])

        return item


# Validation and test datasets
val_dataset = NewsDataset(X_val_rb, y_val_rb)
test_dataset = NewsDataset(test_df["text"], test_df["label"])

val_loader = DataLoader(val_dataset, batch_size=16)
test_loader = DataLoader(test_dataset, batch_size=16)

# 25K training loader
train_loader_25k = DataLoader(
    NewsDataset(X_25k, y_25k),
    batch_size=16,
    shuffle=True
)

# 80K training loader
train_loader_80k = DataLoader(
    NewsDataset(X_80k, y_80k),
    batch_size=16,
    shuffle=True
)

# %%
# ============================================================
# RoBERTa 25K - Training for 3 Epochs
# ============================================================

model_25k = RobertaForSequenceClassification.from_pretrained(
    "roberta-base",
    num_labels=4
).to(device)

optimizer = AdamW(model_25k.parameters(), lr=2e-5)

for epoch in range(3):

    model_25k.train()
    total_loss = 0

    for batch in tqdm(
        train_loader_25k,
        desc=f"25K Epoch {epoch+1}/3"
    ):

        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()

        outputs = model_25k(**batch)

        outputs.loss.backward()
        optimizer.step()

        total_loss += outputs.loss.item()

    print(
        f"Epoch {epoch+1} Loss:",
        round(total_loss / len(train_loader_25k), 4)
    )

# %%
# ============================================================
# RoBERTa 25K - Validation
# ============================================================

model_25k.eval()

val_pred_25k = []
val_actual_25k = []

with torch.no_grad():

    for batch in tqdm(val_loader):

        labels = batch["labels"]

        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model_25k(**batch)

        predictions = torch.argmax(outputs.logits, dim=1)

        val_pred_25k.extend(predictions.cpu().numpy())
        val_actual_25k.extend(labels.numpy())

val_accuracy_25k = accuracy_score(
    val_actual_25k,
    val_pred_25k
)

print(
    "25K Validation Accuracy:",
    round(val_accuracy_25k * 100, 2), "%"
)

# %%
# ============================================================
# RoBERTa 25K - Test Evaluation
# ============================================================

test_pred_25k = []
test_actual_25k = []

with torch.no_grad():

    for batch in tqdm(test_loader):

        labels = batch["labels"]

        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model_25k(**batch)

        predictions = torch.argmax(outputs.logits, dim=1)

        test_pred_25k.extend(predictions.cpu().numpy())
        test_actual_25k.extend(labels.numpy())

roberta_25k_test_accuracy = accuracy_score(
    test_actual_25k,
    test_pred_25k
)

print(
    "25K Test Accuracy:",
    round(roberta_25k_test_accuracy * 100, 2), "%"
)

print("\nClassification Report:")
print(classification_report(test_actual_25k, test_pred_25k))

print("\nConfusion Matrix:")
print(confusion_matrix(test_actual_25k, test_pred_25k))

# %%
# ============================================================
# RoBERTa 80K - Training for 3 Epochs
# ============================================================

model_80k = RobertaForSequenceClassification.from_pretrained(
    "roberta-base",
    num_labels=4
).to(device)

optimizer = AdamW(model_80k.parameters(), lr=2e-5)

for epoch in range(3):

    model_80k.train()
    total_loss = 0

    for batch in tqdm(
        train_loader_80k,
        desc=f"80K Epoch {epoch+1}/3"
    ):

        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()

        outputs = model_80k(**batch)

        outputs.loss.backward()
        optimizer.step()

        total_loss += outputs.loss.item()

    print(
        f"Epoch {epoch+1} Loss:",
        round(total_loss / len(train_loader_80k), 4)
    )

# %%
# ============================================================
# RoBERTa 80K - Validation
# ============================================================

model_80k.eval()

val_pred_80k = []
val_actual_80k = []

with torch.no_grad():

    for batch in tqdm(val_loader):

        labels = batch["labels"]

        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model_80k(**batch)

        predictions = torch.argmax(outputs.logits, dim=1)

        val_pred_80k.extend(predictions.cpu().numpy())
        val_actual_80k.extend(labels.numpy())

val_accuracy_80k = accuracy_score(
    val_actual_80k,
    val_pred_80k
)

print(
    "80K Validation Accuracy:",
    round(val_accuracy_80k * 100, 2), "%"
)

# %%
# ============================================================
# RoBERTa 80K - Test Evaluation
# ============================================================

test_pred_80k = []
test_actual_80k = []

with torch.no_grad():

    for batch in tqdm(test_loader):

        labels = batch["labels"]

        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model_80k(**batch)

        predictions = torch.argmax(outputs.logits, dim=1)

        test_pred_80k.extend(predictions.cpu().numpy())
        test_actual_80k.extend(labels.numpy())

roberta_80k_test_accuracy = accuracy_score(
    test_actual_80k,
    test_pred_80k
)

print(
    "80K Test Accuracy:",
    round(roberta_80k_test_accuracy * 100, 2), "%"
)

print("\nClassification Report:")
print(classification_report(test_actual_80k, test_pred_80k))

print("\nConfusion Matrix:")
print(confusion_matrix(test_actual_80k, test_pred_80k))

# %%
# Save the final RoBERTa 80K model
model_80k.save_pretrained("roberta_80k_model")
tokenizer.save_pretrained("roberta_80k_model")

print("RoBERTa 80K model saved successfully.")

# %%
# ============================================================
# Final Model Comparison
# ============================================================

final_results = {
    "Logistic Regression": 91.39,
    "Naive Bayes": 90.03,
    "SVM": 91.33,
    "RoBERTa 25K": roberta_25k_test_accuracy * 100,
    "RoBERTa 80K": roberta_80k_test_accuracy * 100
}

comparison_df = pd.DataFrame(
    list(final_results.items()),
    columns=["Model", "Test Accuracy (%)"]
)

print(comparison_df)


# Plot model performance
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["Test Accuracy (%)"]
)

plt.xlabel("Model")
plt.ylabel("Test Accuracy (%)")
plt.title("Final Model Performance Comparison")
plt.ylim(0, 100)
plt.xticks(rotation=15)

plt.show()


# Save results for Power BI
comparison_df.to_csv(
    "final_model_comparison.csv",
    index=False
)

# %% [markdown]
# # 11. RoBERTa Error Analysis
# 
# In this section, we analyze the misclassified news headlines to identify
# common patterns and understand the reasons behind RoBERTa's classification errors.

# %%
# ============================================================
# RoBERTa - Error Analysis
# ============================================================

# Label names
label_names = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

# Create DataFrame with actual and predicted labels
error_analysis_df = pd.DataFrame({
    "text": test_df["text"],
    "actual_label": test_actual_80k,
    "predicted_label": test_pred_80k
})

# Convert numbers to category names
error_analysis_df["actual_label"] = error_analysis_df["actual_label"].map(label_names)
error_analysis_df["predicted_label"] = error_analysis_df["predicted_label"].map(label_names)

# Keep only incorrectly classified news
misclassified_df = error_analysis_df[
    error_analysis_df["actual_label"] != error_analysis_df["predicted_label"]
]

print("Total misclassified samples:", len(misclassified_df))

# Display first 10 errors
misclassified_df.head(10)

# %%
error_pairs = pd.crosstab(
    misclassified_df["actual_label"],
    misclassified_df["predicted_label"]
)

error_pairs

# %%
# Visualize RoBERTa classification errors

plt.figure(figsize=(8, 6))

sns.heatmap(
    error_pairs,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("RoBERTa Error Distribution")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.show()

# %%
# Show Business headlines incorrectly predicted as Sci/Tech

business_scitech_errors = misclassified_df[
    (misclassified_df["actual_label"] == "Business") &
    (misclassified_df["predicted_label"] == "Sci/Tech")
]

business_scitech_errors.head(15)

# %%
# Save all RoBERTa misclassified samples
misclassified_df.to_csv("roberta_error_analysis.csv", index=False)

print("RoBERTa error analysis saved successfully.")

# %%
# Show World headlines incorrectly predicted as Business

world_business_errors = misclassified_df[
    (misclassified_df["actual_label"] == "World") &
    (misclassified_df["predicted_label"] == "Business")
]

world_business_errors.head(15)

# %%
# Error rate for each actual class

class_error_rate = pd.crosstab(
    error_analysis_df["actual_label"],
    error_analysis_df["predicted_label"]
)

class_error_rate["Total"] = class_error_rate.sum(axis=1)

class_error_rate["Errors"] = (
    class_error_rate["Total"]
    - class_error_rate.index.map(
        lambda x: class_error_rate.loc[x, x]
    )
)

class_error_rate["Error Rate (%)"] = (
    class_error_rate["Errors"]
    / class_error_rate["Total"]
    * 100
)

class_error_rate

# %%
# Plot error rate by class

plt.figure(figsize=(8, 5))

plt.bar(
    class_error_rate.index,
    class_error_rate["Error Rate (%)"]
)

plt.xlabel("Actual Class")
plt.ylabel("Error Rate (%)")
plt.title("RoBERTa Error Rate by Class")

plt.show()

# %%
# Save RoBERTa error rate by class

class_error_rate.to_csv("roberta_class_error_rate.csv")

print("Error rate analysis saved successfully.")

# %% [markdown]
# # 12. RoBERTa Custom Prediction
# 
# In this section, we test the fine-tuned RoBERTa model on a new news headline
# and observe its predicted category.

# %%
# ============================================================
# RoBERTa - Custom News Prediction
# ============================================================

# Enter a new news headline
new_headline = "Apple launches a new smartphone with advanced technology"

# Tokenize the headline
encoding = tokenizer(
    new_headline,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=128
)

# Move input to GPU
encoding = {
    key: value.to(device)
    for key, value in encoding.items()
}

# Make prediction using the final 10K model
model_80k.eval()

with torch.no_grad():
    outputs = model_80k(**encoding)

prediction = torch.argmax(outputs.logits, dim=1).item()

# Convert prediction to category
print("Predicted Category:", label_names[prediction])

# %% [markdown]
# #Conclusion
# This project developed a news headline classification system using traditional
# machine learning and transformer-based NLP techniques on the **AG News dataset**.
# 
# ### Dataset and Data Usage
# 
# - The dataset contains **127,600 news headlines** in total:
#   - **120,000 training samples**
#   - **7,600 test samples**
# - For the traditional machine learning models, the **120,000 training samples**
#   were divided into:
#   - **96,000 training samples (80%)**
#   - **24,000 validation samples (20%)**
# - TF-IDF features were used to train **Logistic Regression, Naïve Bayes, and SVM**.
# - For RoBERTa, the same **24,000 validation samples** and **7,600 test samples**
# were kept fixed.
# 
# Two separate training experiments were performed:
# 
# **Experiment 1 — 25K RoBERTa**
# - **25,000 → Training**
# - **24,000 → Validation**
# - **7,600 → Test**
# - Training performed for **3 epochs**
# - Test Accuracy: **93.46%**
# 
# **Experiment 2 — 80K RoBERTa**
# - **80,000 → Training**
# - **24,000 → Validation**
# - **7,600 → Test**
# - Training performed for **3 epochs**
# - Test Accuracy: **94.38%**
# 
# Thus, the effect of increasing RoBERTa's training data from **25K to 80K**
# was directly evaluated while keeping the validation and test sets the same.
# 
# ### Final Results
# 
# | Model | Training Data | Test Accuracy |
# |---|---:|---:|
# | Logistic Regression | 96,000 | **91.41%** |
# | Naïve Bayes | 96,000 | **90.03%** |
# | SVM | 96,000 | **91.33%** |
# | RoBERTa | 25,000 | **93.46%** |
# | **RoBERTa** | **80,000** | **94.38%** |
# 
# RoBERTa with **80K training samples achieved the highest test accuracy of
# 94.38%**, outperforming all three traditional machine learning models.
# 
# Error analysis was also performed to identify misclassified headlines and
# understand the model's limitations. Overall, the results demonstrate that
# increasing the training data and applying effective fine-tuning can significantly
# improve transformer-based news classification performance.

# %%
from google.colab import drive
drive.mount('/content/drive')

# %%
model_80k.save_pretrained(
    "/content/drive/MyDrive/NLP_Project/roberta_80k_model"
)

tokenizer.save_pretrained(
    "/content/drive/MyDrive/NLP_Project/roberta_80k_model"
)

print("RoBERTa 80K saved permanently to Google Drive.")

# %%
model_25k.save_pretrained(
    "/content/drive/MyDrive/NLP_Project/roberta_25k_model"
)

tokenizer.save_pretrained(
    "/content/drive/MyDrive/NLP_Project/roberta_25k_model"
)


