import pandas as pd
import pickle
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import train_test_split
import xgboost as xgb


df = pd.read_csv("Breast_cancer_dataset.csv")


df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=1)
df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=1)

y_full_train = (df_full_train.diagnosis == "M").astype(int).reset_index(drop=True)
y_train = (df_train.diagnosis == "M").astype(int).reset_index(drop=True)
y_val = (df_val.diagnosis == "M").astype(int).reset_index(drop=True)
y_test = (df_test.diagnosis == "M").astype(int).reset_index(drop=True)

for frame in (df_full_train, df_train, df_val, df_test):
    del frame["diagnosis"]


dv = DictVectorizer(sparse=False)

dicts_full_train = df_full_train.to_dict(orient="records")
X_full_train = dv.fit_transform(dicts_full_train)

dicts_test = df_test.to_dict(orient="records")
X_test = dv.transform(dicts_test)


feature_names = dv.get_feature_names_out().astype(str).tolist()

dfulltrain = xgb.DMatrix(
    X_full_train,
    label=y_full_train,
    feature_names=feature_names,
)


xgb_params = {
    "eta": 0.3,
    "max_depth": 3,
    "min_child_weight": 1,
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "verbosity": 1,
    "nthread": -1,
    "seed": 1,
    "n_jobs": -1,
}


xgb_model_final = xgb.train(
    params=xgb_params,
    dtrain=dfulltrain,
    num_boost_round=150,
)


with open("dv.bin", "wb") as f_out:
    pickle.dump(dv, f_out)


with open("xgb_model.bin", "wb") as f_out:
    pickle.dump(xgb_model_final, f_out)

print("Model and DictVectorizer saved: xgb_model.bin, dv.bin")

