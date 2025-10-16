import numpy as np
import pandas as pd
import os
import joblib
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import root_mean_squared_error
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score


MODEL_FILE_CALIFORNIA= "MODELFILECALIFORNIA.pkl"
PIPELINE_FILE_CALIFORNIA= "PIPELINEFILECALIFORNIA.pkl"


def build_pipeline(num_aatribs, cat_attribs):
    # creating num pipeline

    num_pipeline = Pipeline([("scaler", StandardScaler()), 
                            ("impute", SimpleImputer(strategy="median"))])


    # creating cat pipeline
    cat_pipeline = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))])

    # creating full pipeline

    full_pipeline = ColumnTransformer([("num", num_pipeline, num_attribs), 
                                    ("cat", cat_pipeline, cat_attribs)])
    
    return  full_pipeline

if not os.path.exists(MODEL_FILE_CALIFORNIA):
    
    # load the housing dataset

    df = pd.read_csv("housing.csv")

    # creating a stratified set

    df["income_cat"]=pd.cut(df["median_income"], 
                            bins=[0.0,1.5,3.0,4.5,6.0,np.inf], 
                            labels=[1,2,3,4,5])


    split=StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=50)


    for train_index, test_index in split.split(df, df["income_cat"]):
        df.loc[test_index].drop("income_cat", axis=1).to_csv("INPUTCALIFORNIA.csv", index=False)
        df= df.loc[train_index].drop("income_cat", axis=1)

    # separate features and labels

    housing_features = df.drop("median_house_value", axis=1)
    housing_labels= df["median_house_value"].copy()

    # separating num and cat attribs

    num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.to_list()

    cat_attribs= ["ocean_proximity"]


    pipeline = build_pipeline(num_attribs, cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features)
    print(housing_prepared)
    
    model =RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    joblib.dump(model, MODEL_FILE_CALIFORNIA)
    joblib.dump(pipeline, PIPELINE_FILE_CALIFORNIA)

    print("MODEL  IS TRAINED CONGRATS !")

else:
    # lets do inference

    model=joblib.load(MODEL_FILE_CALIFORNIA)
    pipeline=joblib.load(PIPELINE_FILE_CALIFORNIA)

    input_data = pd.read_csv("INPUTCALIFORNIA.csv")
    tranformed_data = pipeline.transform(input_data)
    predictions = model.predict(tranformed_data)
    input_data["median_house_value"]= predictions

    input_data.to_csv("OUTPUTCALIFORNIA.csv", index = False)

    print("INFERENCE IS COMPLETED")
