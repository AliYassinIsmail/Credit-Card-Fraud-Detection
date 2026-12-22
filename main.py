
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler,SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import precision_recall_curve,f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import cross_val_predict,StratifiedKFold
from imblearn.pipeline import make_pipeline as make_pipeline_imb
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import PolynomialFeatures
class project:
    def __init__(self,c):
        self.config=c
    def handle_data(self, df2, istrain=True, fitted_scaler=None):
        df = df2.copy()
        df["Amount"] = np.log1p(df["Amount"]) 
        df["hour"] = (df["Time"] // (60 * 60)) % 24
        df['Is_Night'] = df['hour'].apply(lambda x: 1 if (x >= 23 or x < 5) else 0)
        t = df["Class"]
        df = df.drop(columns=["Class", "Time"])
    
        return df ,t

    def evaluate_model(self,df,model):
        x_train, y_train=self.handle_data(pd.read_csv(self.config["data"]["train_path"]))
        x_val, y_val=self.handle_data(df)
        cols_to_scale = [col for col in x_train.columns if col != 'Is_Night']
        preprocessor=ColumnTransformer(
        transformers=[
                ('scale_num', StandardScaler(), cols_to_scale)
            ],
            remainder='passthrough'
        )
        pip=make_pipeline_imb(
        preprocessor,
        RandomOverSampler(random_state=10),
        model
        )
        kf=StratifiedKFold(n_splits=self.config["cross_validation"]["n_splits"],shuffle=True,
                           random_state=self.config["cross_validation"]["random_state"])
        cv_probs = cross_val_predict(pip, x_train, y_train, cv=kf, method='predict_proba')[:, 1]
        percision,recall,threshold=precision_recall_curve(y_train,cv_probs)
        f1_scoreme=2*percision[:-1]*recall[:-1]/(percision[:-1]+recall[:-1]+1e-9)
        index=np.argmax(f1_scoreme)
        pip.fit(x_train,y_train)
        predict_prob=pip.predict_proba(x_val)[:,1]
        predict=(predict_prob>=threshold[index]).astype(int)
        model_name = model.__class__.__name__
        print(f"f1_score by {model_name} model = {f1_score(y_val,predict)}")


  