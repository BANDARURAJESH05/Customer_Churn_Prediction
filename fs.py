'''

'''
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from scipy.stats import pearsonr
from sklearn.feature_selection import VarianceThreshold
from log_code import setup_logging
logger = setup_logging("fs")


def select_best_columns(X_train, X_test, y_train, y_test):
    try:
        # constant Technique
        logger.info(f"============================================ConstantTechnique==========================================")
        logger.info(f"Before Constant Technoque X_train Columns and shape : {X_train.columns} : {X_train.shape}")
        logger.info(f"Before Constant TechnoqueX_test Columns and shape : {X_test.columns} : {X_test.shape}")

        con_obj = VarianceThreshold(threshold=0.0)
        con_obj.fit(X_train)
        logger.info(f"Columns to Remove : {X_train.columns[~con_obj.get_support()]}") # here no cols to remove
        logger.info(f"After Constant Technoque X_train Columns and shape : {X_train.columns} : {X_train.shape}")
        logger.info(f"After Constant TechnoqueX_test Columns and shape : {X_test.columns} : {X_test.shape}")

        # Quasi constant Technique
        logger.info(f"============================================Quasi ConstantTechnique==========================================")
        logger.info(f"Before Quasi Constant Technoque X_train Columns and shape : {X_train.columns} : {X_train.shape}")
        logger.info(f"Before Quasi Constant TechnoqueX_test Columns and shape : {X_test.columns} : {X_test.shape}")


        quasicon_obj = VarianceThreshold(threshold=0.1)
        quasicon_obj.fit(X_train)
        logger.info(f"Columns to Remove : {X_train.columns[~quasicon_obj.get_support()]}")  # here no cols to remove
        logger.info(f"After Quasi Constant Technoque X_train Columns and shape : {X_train.columns} : {X_train.shape}")
        logger.info(f"After Quasi Constant TechnoqueX_test Columns and shape : {X_test.columns} : {X_test.shape}")

        # Correlation with Hypothesis Technique
        logger.info(f"============================================Correlation with Hypothesis Technique==========================================")
        logger.info(f"Before Hypothesis Technoque X_train Columns and shape : {X_train.columns} : {X_train.shape}")
        logger.info(f"Before Hypothesis TechnoqueX_test Columns and shape : {X_test.columns} : {X_test.shape}")

        corr_p_values = []
        for i in X_train.columns:
            values = pearsonr(X_train[i], y_train)
            corr_p_values.append(values)
        corr_p_values = np.array(corr_p_values)
        p_values = corr_p_values[:, 1]
        # plt.figure(figsize=(5,3))
        # plt.title("Hypo Testing")
        # plt.xlabel("column names")
        # plt.ylabel("p_values for each independent columns")
        # plt.bar(X_train.columns, p_values)
        # plt.show()

        logger.info(f'p-values:{p_values}')
        c = 0
        for i in p_values:
            if i > 0.05:
                logger.info(f'{X_train.columns[c]}: {i}')
            c += 1
        logger.info(f"After Hypothesis Technoque X_train Columns and shape : {X_train.columns} : {X_train.shape}")
        logger.info(f"After Hypothesis TechnoqueX_test Columns and shape : {X_test.columns} : {X_test.shape}")
        return X_train,X_test



    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")


