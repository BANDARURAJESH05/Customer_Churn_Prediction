"""

"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import warnings
warnings.filterwarnings("ignore")
from log_code import setup_logging
logger = setup_logging("main")  # Here we are calling the function from the log_code file
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from handling_missing_values import missing_value_techniques
from vt_outliers_checking import variable_transformation_outliers
from fs import select_best_columns
from cat_to_num import cat_to_numerical_convert
from data_balancing import balance_data
from all_models import models_training
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import pickle



class CUSTOMER_RETENTION_SYSTEM:
    def __init__(self,path):
        try:
            self.path = path
            self.df = pd.read_csv(self.path)
            logger.info(f"{self.df}")
            logger.info(f"\n Total No.Of Row and Columns : {self.df.shape}")
            logger.info(f"\n Total null values : {self.df.isnull().sum()}")
            self.df.drop(['customerID'], axis=1, inplace=True)
            self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges'], errors='coerce') # Convert TotalCharges into numerical format and Invalid values into NaN.
            logger.info(f"Total null values : {self.df.isnull().sum()}")

            self.X = self.df.iloc[: , : -1] # all independent columns except dependent column
            self.y = self.df.iloc[: , -1] # all dependent column
            self.y = self.y.map({'Yes' : 1, 'No' : 0}).astype(int)
            self.X_train,self.X_test,self.y_train,self.y_test = train_test_split(self.X,self.y,test_size= 0.2, random_state= 42)
            self.X_train = self.X_train.reset_index(drop=True)
            self.X_test = self.X_test.reset_index(drop=True)
            self.y_train = self.y_train.reset_index(drop=True)
            self.y_test = self.y_test.reset_index(drop=True)
            logger.info(f"Training dataset size : \n {self.X_train.shape} ===> {self.y_train.shape}")
            logger.info(f"Testing dataset size: \n {self.X_test.shape} ===> {self.y_test.shape}")



        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")



    def handle_missing_values(self):
        try:
            logger.info(f"==============================================Handling Missing Values========================================================")
            logger.info(f" Before Applying Technique On X_train :\n {self.X_train.isnull().sum()}")
            logger.info(f" Before Applying Technique On X_test: \n {self.X_test.isnull().sum()}")
            logger.info(f"===========================================================================")

            self.X_train,self.X_test = missing_value_techniques(self.X_train , self.X_test)

            logger.info(f" After Applying Technique On X_train :\n  {self.X_train.isnull().sum()}")
            logger.info(f" After Applying Technique On X_test : \n {self.X_test.isnull().sum()}")

        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")



    def splitting_data_clearly(self):
        try:
            logger.info(f"=========================================================splitting data===========================================================================")
            self.X_train_numerical = self.X_train.select_dtypes(exclude='object')
            self.X_train_categorical = self.X_train.select_dtypes(include="object")
            self.X_test_numerical = self.X_test.select_dtypes(exclude='object')
            self.X_test_categorical = self.X_test.select_dtypes(include="object")

            logger.info(f"Train Numerical columns : {self.X_train_numerical.shape} : \n : {self.X_train_numerical.columns}")
            logger.info(f"Test Numerical columns : {self.X_test_numerical.shape} : \n : {self.X_test_numerical.columns}")
            logger.info(f"Train Categorical columns : {self.X_train_categorical.shape} : \n : {self.X_train_categorical.columns}")
            logger.info(f"Test Categorical columns : {self.X_test_categorical.shape} : \n : {self.X_test_categorical.columns}")

            logger.info(f"\n {self.X_train_numerical.columns}")

        except Exception as e:
                er_type, er_msg, er_line = sys.exc_info()
                logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")



    def vt_outliers(self):
        try:
            variable_transformation_outliers(self.X_train_numerical,self.X_test_numerical)
            # self.X_train_numerical = vt_main(self.X_train_numerical)
        except Exception as e:
            er_type,er_msg,er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")



    def feature_selection(self):
        try:
            logger.info(f"========================================Feature Selection===========================================")
            logger.info(f"Training data Before feature selection : \n {self.X_train_numerical}")
            logger.info(f"Testing data Before feature selection : \n {self.X_test_numerical}")
            self.X_train_numerical,self.X_test_numerical = select_best_columns(self.X_train_numerical,self.X_test_numerical,self.y_train,self.y_test)
            logger.info(f"Training data After feature selection :\n {self.X_train_numerical}")
            logger.info(f"Testing data After feature selection : \n {self.X_test_numerical}")
        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")

    def categorical_to_numerical(self):
        try:
            logger.info('\n\n=========================== Categorical to numerical  Selection =============================================\n')
            logger.info(f'Before converting training data: \n {self.X_train_categorical.head(10)}')
            logger.info(f'Before converting test data: \n {self.X_test_categorical.head(10)}')
            self.X_train_categorical, self.X_test_categorical = cat_to_numerical_convert(self.X_train_categorical, self.X_test_categorical)
            logger.info(f'After converting training data: \n {self.X_train_categorical.head(10)}')
            logger.info(f'After converting training data: \n {self.X_test_categorical.head(10)}')
            logger.info('\n\n=========================== Final  Selection =============================================\n')

            self.X_train_numerical.reset_index(drop=True, inplace=True)
            self.X_test_numerical.reset_index(drop=True, inplace=True)
            self.X_train_categorical.reset_index(drop=True, inplace=True)
            self.X_test_categorical.reset_index(drop=True, inplace=True)
            self.X_train_cat_to_num = pd.concat([self.X_train_categorical, self.X_train_numerical], axis=1)
            self.X_test_cat_to_num = pd.concat([self.X_test_categorical, self.X_test_numerical], axis=1)

            logger.info(f"\n {self.X_train_cat_to_num}")
            logger.info(f"\n {self.X_test_cat_to_num}")

        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")

    def balancing_and_scaling(self):
        try:
            self.X_train_bal, self.y_train_bal = balance_data(self.X_train_cat_to_num,self.y_train)
            self.scale_obj = StandardScaler().set_output(transform="pandas")
            self.scale_obj.fit(self.X_train_bal)
            self.X_train_final = self.scale_obj.transform(self.X_train_bal)
            self.X_test_final = self.scale_obj.transform(self.X_test_cat_to_num)
            logger.info(f"=========================================Final data=======================================")

            logger.info(f"Final train data shape:\n {self.X_train_final.shape} \n final train data columns : \n {self.X_train_final.columns} \n total columns: {len(self.X_train_final.columns)}")
            logger.info(f"Final test data shape:\n {self.X_test_final.shape} \n final test data columns : \n {self.X_test_final.columns} \n total columns : {len(self.X_test_final.columns)}")
            self.X_train_final = self.scale_obj.transform(self.X_train_bal)
            self.X_test_final = self.scale_obj.transform(self.X_test_cat_to_num)


            with open("scaler.pkl", "wb") as t:
                pickle.dump(self.scale_obj, t)

        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")


    def model_training(self):
        try:
            # models_training(self.X_train_final,self.X_test_final,self.y_train_bal,self.y_test)
            # params = {
            #     "estimator": [
            #         DecisionTreeClassifier(max_depth=1, random_state=42),
            #         DecisionTreeClassifier(max_depth=2, random_state=42),
            #         DecisionTreeClassifier(max_depth=3, random_state=42),
            #         DecisionTreeClassifier(max_depth=4, random_state=42),
            #     ],
            #     "n_estimators": [50, 100, 200, 300, 500, 800],
            #     "learning_rate": [0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
            # }
            #
            # ab_obj = AdaBoostClassifier(random_state=42)
            # random_obj = RandomizedSearchCV(
            #     estimator=ab_obj,
            #     param_distributions=params,
            #     n_iter=50,
            #     cv=5,
            #     scoring="roc_auc",
            #     random_state=42,
            #     n_jobs=-1,
            #     verbose=1
            # )
            #
            # # Best_Parameters:'n_estimators': 500, 'learning_rate': 0.1, 'estimator': DecisionTreeClassifier(max_depth=4, random_state=42)
            # random_obj.fit(self.X_train_final, self.y_train_bal)
            # logger.info(f"Best Parameters: {random_obj.best_params_}")
            # logger.info(f"Best Score: {random_obj.best_score_}")
            # ab_obj = random_obj.best_estimator_


            dt = DecisionTreeClassifier(max_depth=4, random_state=42)
            a_boost_obj = AdaBoostClassifier(n_estimators = 500, learning_rate = 0.1, estimator = dt)
            a_boost_obj.fit(self.X_train_final, self.y_train_bal)
            logger.info(f"Test Confusion Matrix : {confusion_matrix(self.y_test, a_boost_obj.predict(self.X_test_final))}")
            logger.info(f"Test Accuracy score: {accuracy_score(self.y_test, a_boost_obj.predict(self.X_test_final))}")
            logger.info(f"Classification Report: {classification_report(self.y_test, a_boost_obj.predict(self.X_test_final))}")

            logger.info(f"=====================sample testing======================")

            abc = np.array([[0.00000e+00, 0.00000e+00, 0.00000e+00, 1.00000e+00, 0.00000e+00, 1.00000e+00, 1.00000e+00,
                             0.00000e+00, 0.00000e+00, 0.00000e+00, 0.00000e+00, 1.00000e+00, 0.00000e+00, 0.00000e+00,
                             0.00000e+00, 0.00000e+00, 0.00000e+00, 1.00000e+00, 0.00000e+00, 1.00000e+00, 1.00000e+00,
                             0.00000e+00, 0.00000e+00, 0.00000e+00, 2.00000e+00, 0.00000e+00, 5.40000e+01, 9.72000e+01,
                             5.12945e+03]])
            abc = self.scale_obj.transform(abc)
            logger.info(a_boost_obj.predict(abc)[0])

            # ========saving model into pickle file===========
            with open("model.pkl", "wb") as f:
                pickle.dump(a_boost_obj, f)

            # with open("scaler.pkl", "wb") as t:
            #     pickle.dump(self.scale_obj, t)

        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")



if __name__ == "__main__":
    try:
        obj = CUSTOMER_RETENTION_SYSTEM("WA_Fn-UseC_-Telco-Customer-Churn.csv")
        obj.handle_missing_values()
        obj.splitting_data_clearly()
        obj.vt_outliers()
        obj.feature_selection()
        obj.categorical_to_numerical()
        obj.balancing_and_scaling()
        obj.model_training()


    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")
