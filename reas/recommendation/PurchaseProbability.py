from datetime import timedelta
import pandas as pd


def predict_purchase_probability_and_date_CWBAB(boughtProduct, recommendedProductList, productDF, overallScore,
                                                lastPurchaseDate, nextPurchaseDay) -> list:
    result = []
    for recommendedProduct in recommendedProductList:
        numerator = 0
        denominator = 0
        for index, row in productDF.iterrows():
            productList = row['reas_product_id']
            if boughtProduct in productList:
                denominator += 1
                if recommendedProduct in productList:
                    numerator += 1

        probability = (numerator + overallScore) / (denominator + 8)
        delta = timedelta(days=nextPurchaseDay)
        nextPurchaseDate = lastPurchaseDate + delta
        timestamp = pd.Timestamp(nextPurchaseDate)
        rowData = {
            "recommendedProduct": recommendedProduct,
            "purchaseProbability": int(probability * 100),
            "PurchaseDate": int(timestamp.timestamp() * 1000)
        }
        result.append(rowData)
    return result


def predict_purchase_probability_and_date_NB(productSequence, recommendedProduct, productDF, overallScore,
                                             lastPurchaseDate, nextPurchaseDay) -> dict:
    result = {}
    numerator = 0
    denominator = 0
    flag = True
    for index, row in productDF.iterrows():
        productList = row['reas_product_id']
        for product in productSequence:
            if product not in productList:
                flag = False
        if flag:
            denominator += 1
            if recommendedProduct in productList:
                numerator += 1
    probability = (numerator + overallScore) / (denominator + 8)
    delta = timedelta(days=nextPurchaseDay)
    nextPurchaseDate = lastPurchaseDate + delta
    timestamp = pd.Timestamp(nextPurchaseDate)
    result = {
        "recommendedProduct": recommendedProduct,
        "purchaseProbability": int(probability * 100),
        "PurchaseDate": int(timestamp.timestamp() * 1000)
    }
    return result


def predict_purchase_probability_and_date_FB(boughtProduct, recommendedProductList, productDF: pd.DataFrame,
                                             overallScore,
                                             lastPurchaseDate) -> list:
    result = []
    for recommendedProduct in recommendedProductList:
        numerator = 0
        denominator = 0
        for index, row in productDF.iterrows():
            productList = row['reas_product_id']
            if boughtProduct in productList:
                denominator += 1
                if recommendedProduct in productList:
                    numerator += 1

        probability = (numerator + overallScore) / (denominator + 8)
        delta = timedelta(days=1)
        nextPurchaseDate = lastPurchaseDate + delta
        timestamp = pd.Timestamp(nextPurchaseDate)
        rowData = {
            "recommendedProduct": recommendedProduct,
            "purchaseProbability": int(probability * 100),
            "PurchaseDate": int(timestamp.timestamp() * 1000)
        }
        result.append(rowData)
    return result
