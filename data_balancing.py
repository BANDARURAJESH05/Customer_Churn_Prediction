'''
in this file we are going to balance the data
'''
import sys
import numpy as np
import pandas as pd
from log_code import setup_logging
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
logger = setup_logging("data_balancing")

def balance_data(X_train, y_train ):
    try:
        logger.info(f"===========================BEFORE BALANCING==========================")
        logger.info(f"Before balancing total {1}'s :{sum(y_train == 1)}")
        logger.info(f"Before balancing total {0}'s :{sum(y_train == 0)}")
        logger.info(f"===========================AFTER BALANCING==========================")
        obj = SMOTE(random_state=42)
        X_train_bal , y_train_bal = obj.fit_resample(X_train , y_train)
        logger.info(f"After Balancing total {1}'s :{sum(y_train_bal == 1)}")
        logger.info(f"After Balancing total {0}'s :{sum(y_train_bal == 0)}")

        return X_train_bal, y_train_bal


    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")
