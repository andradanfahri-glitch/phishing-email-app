import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ==========================
# Membaca Dataset
# ==========================

df = pd.read_csv("Ilma Phishing_Email.csv")

print(df.head())

# Hapus data kosong
df = df.dropna(subset=["Email Text", "Email Type"])

# Ubah menjadi string
df["Email Text"] = df["Email Text"].astype(str)

if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# ==========================
# Menghapus kolom index jika ada
# ==========================

if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# ==========================
# Fitur dan Label
# ==========================

X = df["Email Text"]
y = df["Email Type"]

# ==========================
# TF-IDF
# ==========================

vectorizer = TfidfVectorizer(stop_words="english")

X = vectorizer.fit_transform(X)

# ==========================
# Split Data
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Model
# ==========================

model = MultinomialNB()

model.fit(X_train, y_train)

# ==========================
# Evaluasi
# ==========================

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)

print("Akurasi :", acc)

# ==========================
# Simpan
# ==========================

joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model berhasil disimpan.")