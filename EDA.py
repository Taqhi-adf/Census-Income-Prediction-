import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# load the dataset adult.xls
df = pd.read_csv(r'C:\Users\DELL\Desktop\Projects\Census_Income_Project\adult.xls')
print(df)
# find the Nan values in dataframe
print(df.isnull().sum())
print(df.head())
# find the columns
print(df.columns)
# find the ? values 
print(df['workclass'].value_counts())
print(df[df['workclass']=='?'])
# Handle Missing values
print(df.replace('?',np.nan,inplace=True))
# drop Nan values
df.dropna(inplace=True)
print(df.head())

# Remove Duplicates Rows
df.drop_duplicates(inplace=True)
print(df.head())

print(df.isnull().sum())

# 3️⃣ Fix Inconsistent Data Types
# Example: convert age and hours to numeric
df["age"] = pd.to_numeric(df["age"], errors="coerce")
print(df['age'])

print(df.info())

df["hours.per.week"] = pd.to_numeric(df["hours.per.week"], errors="coerce")
print(df['hours.per.week'])

print(df.head())
# 4️⃣ Strip Whitespace (trailing/leading)
df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)
print(df.head())

# 5️⃣ Correct Typos in Categorical Data
df["sex"].replace({" Male": "Male", "Female ": "Female"}, inplace=True)
print(df['sex'])

print(df.columns)
df.rename(columns={
    'education.num':'education_num',
    'marital.status':'marital_status',
    'capital.gain':'capital_gain',
    'capital.loss':'capital_loss',
    'hours.per.week':'hours_per_week',
    'native.country':'native_country'},inplace=True)
print(df.columns)
print(df['sex'].value_counts())

# 6️⃣ Remove Outliers (Example: IQR for age)
Q1 = df["age"].quantile(0.25)
Q3 = df["age"].quantile(0.75)
IQR = Q3 - Q1
df = df[(df["age"] >= Q1 - 1.5*IQR) & (df["age"] <= Q3 + 1.5*IQR)]

# 7️⃣ Normalize or Scale Numeric Values
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df[["age","hours_per_week"]] = scaler.fit_transform(df[["age","hours_per_week"]])

df[df['age']>2]

df["hours_per_week"].head()

# 8️⃣ Encode Categorical Variables
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])
    
print(df.head())

# 9️⃣ Feature Extraction
# Example: Create "is_senior" from age
df["is_senior"] = (df["age"]).astype(int)
print(df['is_senior'])

# 🔟 Handle Date/Time Fields (if any)
# Example (dummy): df["year"] = pd.to_datetime(df["date"]).dt.year

# 1️⃣1️⃣ Fill or Drop Zero Values
df[df["hours_per_week"] != 0]

# 1️⃣2️⃣ Reorder Columns (optional)
cols = ["age","is_senior"] + [c for c in df.columns if c not in ["age","is_senior"]]
df = df[cols]

# 1️⃣3️⃣ Rename Columns for Clarity
df.rename(columns={"fnlwgt":"final_weight"}, inplace=True)

df['education_num'].head()                 # education is not needed 
# 1️⃣4️⃣ Drop Unnecessary Columns
df.drop(columns=["education_num"], inplace=True, errors="ignore")

print(df.columns)
df["income"].value_counts()  # yes its a imbalance data (class 0 has 22494    class 1    7477)
# 1️⃣5️⃣ Detect Data Imbalance
print("Target Distribution:\n", df["income"].value_counts(normalize=True))
# 1️⃣6️⃣ Remove Non Printable Characters
df.applymap(lambda x: ''.join(ch for ch in x if ch.isprintable()) if isinstance(x,str) else x)
# 1️⃣7️⃣ Handle Negative Values (where not logical)
df[df["hours_per_week"] >= 0]

# 1️⃣8️⃣ Check for Unique Values
for col in df.columns:
    if df[col].nunique() == 1:
        print(f"Dropping column {col} (single unique value)")
        df.drop(columns=[col], inplace=True)

df.nunique().head()

## 1️⃣9️⃣ Back up Cleaned Data
df.to_csv("adult_cleaned.csv", index=False)
print("✅ Data Cleaning Completed! Cleaned dataset saved as 'adult_cleaned.csv'")
# the end