# train_XGB_updated.py
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from urllib.parse import urlparse
import re
import collections
import math

# ==========================
# 1️⃣ Load dataset CSV
# ==========================
data = pd.read_csv(r"C:\Users\PULKIT\Desktop\cyber\balanced_urls.csv")
data.columns = data.columns.str.strip()  # clean column names

print("✅ Dataset loaded. Sample:")
print(data.head())

# ==========================
# 2️⃣ Feature extraction
# ==========================
suspicious_words_list = ['login', 'secure', 'verify', 'account', 'bank', 'update', 'confirm']

def domain_entropy(s):
    if not s or len(s) == 0:
        return 0
    counts = collections.Counter(s)
    entropy = -sum((c/len(s)) * math.log2(c/len(s)) for c in counts.values())
    return entropy

def extract_features(url):
    try:
        u = urlparse(url)
    except:
        return None

    host = u.hostname.lower() if u.hostname else ""
    path = (u.path + u.query).lower() if u.path else ""

    # Existing 9 features
    tld = host.split('.')[-1] if host else ""
    common_tlds = ['com', 'org', 'net', 'gov', 'edu', 'in']
    suspicious_tld = int(tld not in common_tlds)

    is_ip = int(bool(re.match(r'^\d+\.\d+\.\d+\.\d+$', host)))

    # New features
    suspicious_words = int(any(word in url.lower() for word in suspicious_words_list))
    entropy = domain_entropy(host)

    return [
        len(url),                     # URL length
        len(host.split('.')),          # Number of subdomains
        int(bool(re.search(r'\d', url))),  # Contains digits
        int('@' in url),               # Contains @
        int(u.scheme == 'http'),       # HTTP = 1, HTTPS = 0
        len(path.split('/')),          # Number of path segments
        max(len(host.split('-')) - 1, 0),  # Number of hyphens
        suspicious_tld,                # 1 if unusual TLD
        is_ip,                          # 1 if host is an IP address
        suspicious_words,              # New feature: suspicious words
        entropy                        # New feature: domain entropy
    ]

# ==========================
# 3️⃣ Prepare features & labels
# ==========================
features = []
labels = []
label_mapping = {"benign": 0, "malicious": 1}

for _, row in data.iterrows():
    f = extract_features(row['url'])
    if f:
        features.append(f)
        labels.append(label_mapping[row['label'].lower()])

X_train = np.array(features, dtype=float)
y_train = np.array(labels)

print(f"✅ Loaded {len(X_train)} URLs for training")

# ==========================
# 4️⃣ Train XGBoost model
# ==========================
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    objective="binary:logistic",  # binary classification
    use_label_encoder=False,
    eval_metric="logloss"
)

model.fit(X_train, y_train)
print("✅ Model trained successfully")

# ==========================
# 5️⃣ Save trained model
# ==========================
joblib.dump(model, "xgb_url_model.pkl")
print("✅ Model saved as xgb_url_model.pkl")