'''

'''

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from log_code import setup_logging
logger = setup_logging("cat_to_num")

from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder

def onehot_encode(X_train,X_test):
    try:
        logger.info(f'==========================================one hot encoding===================================')
        logger.info(f'Before one hot training data is:\n{X_train.head(10)}')
        logger.info(f'Before one hot testing data is:\n{X_test.head(10)}')
        logger.info(f"{X_train.columns}")
        one_obj=OneHotEncoder(drop='first')
        one_obj.fit(X_train)
        result = one_obj.transform(X_train).toarray()
        result_1 = one_obj.transform(X_test).toarray()
        val = pd.DataFrame(data=result, columns=one_obj.get_feature_names_out())
        val_1 = pd.DataFrame(data=result_1, columns=one_obj.get_feature_names_out())
        logger.info(f'After one hot training data is:\n{val.head(10)}')
        logger.info(f'After one hot testing data is:\n{val_1.head(10)}')
        return val, val_1

    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")

def ordinal_encode(x_train,x_test):
    try:
        logger.info(f'==========================================Ordinal encoding===================================')
        logger.info(f'Before ordinal training data is:\n{x_train.head(10)}')
        logger.info(f'Before ordinal testing data is:\n{x_test.head(10)}')
        ordinal_obj=OrdinalEncoder()
        ordinal_obj.fit(x_train)
        result_2= ordinal_obj.transform(x_train)
        result_3 = ordinal_obj.transform(x_test)
        val_2 = pd.DataFrame(data=result_2, columns=ordinal_obj.get_feature_names_out() + "_res")
        val_3 = pd.DataFrame(data=result_3, columns=ordinal_obj.get_feature_names_out() + "_res")
        logger.info(f'After ordinal training data is:\n{val_2.head(10)}')
        logger.info(f'After ordinal testing data is:\n{val_3.head(10)}')
        return val_2, val_3

    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")




def cat_to_numerical_convert(X_train,X_test):
    try:
        logger.info(f"categorical column names and Columns of X_train : \n{X_train.columns} \n{X_train.head(10)}")
        logger.info(f"categorical column Names and Columns of X_test : \n{X_test.columns} \n{X_test.head(10)}")

        ord1 = pd.DataFrame(X_train['Contract'])
        ord2 = pd.DataFrame(X_test['Contract'])
        X_train.drop('Contract', axis=1, inplace=True)
        X_test.drop('Contract', axis=1, inplace=True)
        onehot_var1,onehot_var2 = onehot_encode(X_train, X_test)
        ordinal_var1, ordinal_var2 = ordinal_encode(ord1, ord2)
        final_data1 = pd.concat([onehot_var1, ordinal_var1], axis=1)
        final_data2 = pd.concat([onehot_var2, ordinal_var2], axis=1)
        return final_data1, final_data2

    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")
