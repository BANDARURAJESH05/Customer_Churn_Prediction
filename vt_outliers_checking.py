"""

"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


import sklearn
from log_code import setup_logging
logger = setup_logging("vt_outliers_checking")

import warnings
warnings.filterwarnings("ignore")


def variable_transformation_outliers(X_train , X_test):
    try:
        logger.info(f"\n {X_train}")
        logger.info(f"\n {X_train}")
        plt.figure(figsize=(8,3))
#         for i in X_train.columns:
#             plt.subplot(1,2,1)
#             X_train[i].plot(kind = 'kde')
#             plt.legend(loc=0)
#             plt.subplot(1,2,2)
#             sns.boxplot(x = X_train[i])
#             plt.show()
#         # here we are getting only one outlier in senior cititzen column it is binary column so do not perform vt
#
    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_type} reason : {er_msg}")


