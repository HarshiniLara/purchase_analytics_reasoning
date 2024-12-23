"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   18/07/23

"""

import pandas as pd
from src.PurchaseAnalytics.reas.recommendation.core.algorithms.RebuyRecommendation import rebuyRecommendationTrain
import pickle

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
# inputDF = pd.read_csv('/Users/jai-16318/Desktop/recommendation/transaction.csv')
l=[["ega","iphone","2012-02-29"],["ega","iphone","2016-02-29"],["ega","iphone","2020-02-29"],["ega","iphone","2024-02-29"],
   ["ega","iphone1","2012-02-28"],["ega","iphone1","2016-02-28"],["ega","iphone1","2020-02-28"],["ega","iphone1","2024-02-28"],
   ["deeps","iphone","2012-02-29"],["deeps","iphone","2016-02-29"],["deeps","iphone","2020-02-29"],["deeps","iphone","2024-02-29"],
   ["deeps","iphone1","2012-02-28"],["deeps","iphone1","2016-02-28"],["deeps","iphone1","2020-02-28"],["deeps","iphone1","2024-02-28"]]
inputDF = pd.DataFrame(l,columns=["USERCOLUMN","PRODUCTCOLUMN","CLOSINGDATE"])
print(inputDF)
inputDF["CLOSINGDATE"] = pd.to_datetime(inputDF["CLOSINGDATE"])
inputDF.rename(columns={"USERCOLUMN": "reas_user_id", "PRODUCTCOLUMN": 'reas_product_id',
                                "CLOSINGDATE": 'reas_timestamp'}, inplace=True)
model = pickle.load(open('/Users/jai-16318/Desktop/RebuyGlobalModelPython.pkl', 'rb'))
r = rebuyRecommendationTrain(inputDF,123456,"6,7",model)
print(r)


