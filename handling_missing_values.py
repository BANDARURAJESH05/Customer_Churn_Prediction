"""
Here we handle the Null values
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import warnings

from pandas.core.common import random_state

warnings.filterwarnings("ignore")
from log_code import setup_logging
logger = setup_logging("handling_missing_values")  # Here we are calling the function from the log_code file


def missing_value_techniques(X_train,X_test):
    try:
        m_df = X_train[['TotalCharges']].copy()
        logger.info(f"Null values : {m_df.isnull().sum()}")
        #
        # m_df['Mean_TotalCharges'] = m_df['TotalCharges'].fillna(m_df['TotalCharges'].mean())# using Mean
        #
        # # logger.info(f"mean_null_values : {m_df['Mean_totalcharges'].isnull().sum()}")
        #
        # m_df['Median_TotalCharges'] = m_df['TotalCharges'].fillna(m_df['TotalCharges'].median()) #Using Median
        # m_df['Mode_TotalCharges'] = m_df['TotalCharges'].fillna(m_df['TotalCharges'].mode()[0]) #Using Mode
        # m_df['Arbitary_TotalCharges'] = m_df['TotalCharges'].fillna(999) # Using Arbitary
        # m_df['Constant_TotalCharges'] = np.where(m_df['TotalCharges'].isnull() , 0,m_df["TotalCharges"]) #Using Constant
        # ed = m_df['TotalCharges'].mean() + 3*m_df['TotalCharges'].std()
        # m_df['EOD_TotalCharges'] = m_df['TotalCharges'].fillna(ed)
        #
        # m_df["Random_TotalCharges"] = m_df["TotalCharges"].copy()
        # value = m_df['TotalCharges'].dropna().sample(m_df['TotalCharges'].isnull().sum(),random_state=42) # Using Random Sample technique
        # value.index = m_df[m_df['TotalCharges'].isnull()].index
        # m_df.loc[m_df['TotalCharges'].isnull(), 'Random_TotalCharges'] = value
        # m_df['FFill_TotalCarges'] = m_df['TotalCharges'].fillna(m_df['TotalCharges'].ffill())
        # m_df['Interpolation_TotalCharges'] = m_df['TotalCharges'].fillna(m_df['TotalCharges'].interpolate())
        #
        #
        # logger.info(f"\n {m_df}")
        #
        # ostd = m_df['TotalCharges'].std()
        # logger.info(f"Mean total charge STD : {m_df['Mean_TotalCharges'].std()}")
        # logger.info(f"Median total charge STD : {m_df['Median_TotalCharges'].std()}")
        # logger.info(f"Mode total charge STD : {m_df['Mode_TotalCharges'].std()}")
        # logger.info(f"Arbitary total charge STD : {m_df['Arbitary_TotalCharges'].std()}")
        # logger.info(f"Constant total charge STD : {m_df['Constant_TotalCharges'].std()}")
        # logger.info(f"EOD total charge STD : {m_df['EOD_TotalCharges'].std()}")
        # logger.info(f"Random_sample total charge STD : {m_df['Random_TotalCharges'].std()}")
        # logger.info(f"FFill total charge STD : {m_df['FFill_TotalCarges'].std()}")
        # logger.info(f"Interpolation total charge STD : {m_df['Interpolation_TotalCharges'].std()}")
        #
        # check(m_df,ostd)

        ##======= Mode is the best technique========
        # m_val = X_train['TotalCharges'].mode()[0]
        # X_train['TotalCharges_mode'] = X_train['TotalCharges'].fillna(m_val)
        # X_test['TotalCharges_mode'] = X_test['TotalCharges'].fillna(m_val)
        # X_train.drop(columns =['TotalCharges'],inplace = True)
        # X_test.drop(columns=['TotalCharges'], inplace=True)

        logger.info(f" Before Applying Technique : {X_train.isnull().sum()}")
        logger.info(f" Before Applying Technique : {X_test.isnull().sum()}")
        X_train['TotalCharges'] = pd.to_numeric(X_train['TotalCharges'],errors="coerce")  # Convert TotalCharges into numerical format and Invalid values into NaN.
        X_train['TotalCharges'] = pd.to_numeric(X_train['TotalCharges'],errors="coerce")  # Convert TotalCharges into numerical format and Invalid values into NaN.

        # logger.info(f"{X_train.info()}")

        for i in X_train.columns:
            if X_train[i].isnull().sum()>0:
                X_train[i+"_replaced"] = X_train[i].copy()
                X_test[i + "_replaced"] = X_test[i].copy()
                var = X_train[i].mode()[0]
                var1 = X_test[i].mode()[0]
                X_train.loc[X_train[i].isnull(), i + "_replaced"] = var
                X_test.loc[X_test[i].isnull(), i + "_replaced"] = var1
                X_train = X_train.drop([i],axis=1)
                X_test = X_test.drop([i], axis=1)

        logger.info(f"======================================================================================")

        logger.info(f" After Applying Technique : {X_train.isnull().sum()}")
        logger.info(f" After Applying Technique : {X_test.isnull().sum()}")

        # plt.figure(figsize=(5,3))
        # m_df['TotalCharges'].plot(kind = 'kde', color='r', label = 'original')
        # m_df['Mean_TotalCharges'].plot(kind='kde', color='b', label='mean')
        # m_df['Median_TotalCharges'].plot(kind='kde', color='g', label='median')
        # m_df['Mode_TotalCharges'].plot(kind='kde', color='y', label='mode')
        # m_df['Arbitary_TotalCharges'].plot(kind='kde', color='black', label='arbitary')
        # m_df['Constant_TotalCharges'].plot(kind='kde', color='violet', label='constant')
        # m_df['EOD_TotalCharges'].plot(kind='kde', color='pink', label='eod')
        # m_df['Random_TotalCharges'].plot(kind='kde', color='orange', label='random_TotalCharges')
        # m_df['FFill_TotalCarges'].plot(kind='kde', color='orange', label='ffil')
        # m_df['Interpolation_TotalCharges'].plot(kind='kde', color='orange', label='interpolation')
        # plt.legend(loc = 0)
        # plt.show()
        #
        # logger.info(f"\n{m_df[['TotalCharges', 'Mean_TotalCharges', 'Median_TotalCharges', 'Mode_TotalCharges','Arbitary_TotalCharges',
        #                        'Constant_TotalCharges','EOD_TotalCharges','Random_TotalCharges','FFill_TotalCarges','Interpolation_TotalCharges']].head(10)}")
        #

        return X_train, X_test
        #

    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")



# def check(m_df, value):
#     try:
#         logger.info(f'The original data std values is:{value}')
#         for i in m_df.columns:
#             logger.info(f'values {i} {m_df[i].std()}: diffrence{value - m_df[i].std()}')
#     except Exception as e:
#         er_type, er_msg, er_line = sys.exc_info()
#         logger.info(f'Error line:{er_line.tb_lineno}:due to {er_type}:reason:{er_msg}')






