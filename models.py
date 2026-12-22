from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from main import project
import pandas as pd
class models:
    def __init__(self,c):
        self.config_=c
        self.config=self.config_["models"]
        self.model_lr = LogisticRegression(**self.config["LogisticRegression"])
        self.model_rf = RandomForestClassifier(**self.config["RandomForestClassifier"])
        self.model_xgb = XGBClassifier(**self.config["XGBClassifier"])
        self.model_lgb = LGBMClassifier(**self.config["LGBMClassifier"])
        self.model_cat = CatBoostClassifier(**self.config["CatBoostClassifier"])
        self.model_voting = VotingClassifier(
            estimators=[
                ('lr', self.model_lr),
                ('rf', self.model_rf)
            ],
            voting='soft',
            n_jobs=-1
        )      
    def train_all_models(self,df2):
        df=pd.read_csv(df2)
        model=project(self.config_)
        model.evaluate_model(df,self.model_lr)
        # model.evaluate_model(df,self.model_rf)
        # model.evaluate_model(df,self.model_xgb)
        # model.evaluate_model(df,self.model_lgb)
        # model.evaluate_model(df,self.model_cat )
        # model.evaluate_model(df,self.model_voting )
        