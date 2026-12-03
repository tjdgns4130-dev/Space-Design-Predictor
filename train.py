
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 데이터 불러오기
data = pd.read_csv("train.csv")

# 사용할 특성
features = [
    "OverallQual",
    "GrLivArea",
    "YearBuilt",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "LotArea",
    "KitchenQual",
    "ExterQual"
]

X = data[features]
y = data["SalePrice"]

# 숫자형과 문자형 데이터 구분
numeric_features = [
    "OverallQual", "GrLivArea", "YearBuilt",
    "GarageCars", "TotalBsmtSF", "FullBath", "LotArea"
]

categorical_features = ["KitchenQual", "ExterQual"]

# 데이터 전처리
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_features),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# 예측 모델
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ))
])

# 학습용과 테스트용 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 모델 학습
model.fit(X_train, y_train)

# 성능 평가
predictions = model.predict(X_test)

print("R² 점수:", round(r2_score(y_test, predictions), 3))
print("평균 오차:", round(mean_absolute_error(y_test, predictions)), "달러")

# 모델 저장
joblib.dump(model, "house_price_model.pkl")

print("모델 저장 완료!")
