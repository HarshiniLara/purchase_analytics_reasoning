import logging
import time

import pandas as pd

from src.PurchaseAnalytics.reas.recommendation.core.algorithms.SimilarUserUtils import product_bought_extractor
from src.PurchaseAnalytics.reas.recommendation.utils import Constants
from src.PurchaseAnalytics.similarity.core.similarityEngine import SimilarityEngine


def similarity_train(similarityInput, transactionDF, userAnalysisDF):
    reas_id = similarityInput.getConfigId()
    model_start_time = time.time()
    logging.info(f"REAS :: SimilarUsers :: {reas_id} :: <Model training  initiated> :: {model_start_time}")
    model = None
    extractor_df = None

    try:
        engine = SimilarityEngine()
        model = engine.trainSimilarity(
            similarityInput=similarityInput
        )
        logging.info(f"REAS :: SimilarUsers :: {reas_id} :: extracted df initiated")
        extractor_df = product_bought_extractor(transactionDF, userAnalysisDF)
        logging.info(f"REAS :: SimilarUsers :: {reas_id} :: extracted df successfully extracted")
        extractor_df['productsBought'] = extractor_df['productsBought'].apply(
            lambda x: x[0] if isinstance(x, list) and len(x) > 0 else None)
        extractor_df['reas_user_id'] = extractor_df['reas_user_id'].astype(str)
        model_end_time = time.time()
        logging.info(
            f"REAS :: SimilarUsers :: {reas_id} :: Total Time taken for Model training :: {(model_end_time - model_start_time)}")
    except Exception as e:
        logging.exception(f"REAS :: SimilarUsers :: {reas_id} :: Exception occurred while training similar users {e}")

    return model, extractor_df


def similarity_predict(userDF, transactionDF, similarity_input, predictionDF, model, extracted_df,
                       purchase_probability=False):
    resultDF = None
    model_start_time = time.time()
    reas_id = similarity_input.getConfigId()
    logging.info(f"REAS :: SimilarUsers  prediction started for reas_id  ::  {reas_id} :: Time ::{model_start_time} ")
    unique_column = predictionDF.getDataset().getUniqueColumn()
    try:
        if model is None:
            logging.info(
                f"REAS :: cannot generate similarityResultSet for reas_id  ::  {reas_id} reason is :: model is empty")
            return None
        engine = SimilarityEngine()
        similarityResultSet = engine.predictSimilarity(
            similarityTestInput=predictionDF,
            similarityInput=similarity_input,
            model=model,
            kNearestNeighbors=10
        )
        logging.info(
            f"REAS :: similarityResultSet  generated for reas_id  ::  {reas_id}")
        df_rows = []
        if similarityResultSet is not None:
            for item in similarityResultSet:
                ID = item["ID"]
                similarities = item["similarities"]
                for similarity in similarities:
                    similarity_id = similarity["ID"]
                    similarity_score = similarity["Similarity Score"]
                    matching_attributes = similarity["Feature Match"]
                    df_rows.append([ID, similarity_id, similarity_score, matching_attributes])

        similarity_df = pd.DataFrame(df_rows,
                                     columns=["ID", "Similarity ID", "Similarity Score", "Matching Attributes"])
        similarity_df = similarity_df.groupby('ID').agg(list).reset_index()
        ids_list = []
        similarity_ids_list = []
        similarity_score_list = []
        matching_attributes_list = []
        products_bought_list = []
        longevity_list = []
        for _, row in similarity_df.iterrows():
            id = row['ID']
            new_similarity_id, new_similarity_score, new_matching_attributes, products_bought, longevity = find_matching_ids(
                row, extracted_df)
            ids_list.append(id)
            similarity_ids_list.append(new_similarity_id)
            similarity_score_list.append(new_similarity_score)
            matching_attributes_list.append(new_matching_attributes)
            products_bought_list.append(products_bought)
            longevity_list.append(longevity)
        data_dict = {
            'ID': ids_list,
            'Similarity ID': similarity_ids_list,
            'Similarity Score': similarity_score_list,
            'Matching Attributes': matching_attributes_list,
            'Products Bought': products_bought_list,
            'Longevity': longevity_list
        }
        updated_data_dict = update_missing_rows(predictionDF, transactionDF, data_dict)
        # Create the new DataFrame
        resultDF = pd.DataFrame(updated_data_dict)
        model_end_time = time.time()
        logging.info(f"REAS :: SimilarUsers :: {reas_id} :: <Model prediction  Completed> :: Time :: {model_end_time}")
        logging.info(
            f"REAS :: SimilarUsers :: {reas_id} :: Total Time taken for Model Prediction :: {(model_end_time - model_start_time)}")

    except Exception as e:
        logging.exception(f"REAS :: SimilarUsers :: {reas_id} :: Exception occurred while predicting similar users {e}")
    try:
        if resultDF is not None:
            resultDF.rename(columns={'ID': Constants.USER_ID_COLUMN, 'Similarity ID': 'referenceCustomers',
                                     'Similarity Score': 'scores', "Matching Attributes": "attributes",
                                     'Products Bought': 'products', 'Longevity': Constants.LONGEVITY_LIST_COLUMN},
                            inplace=True)

            remove_product_duplicates(resultDF, extracted_df, transactionDF)
            if purchase_probability is True:
                logging.info(
                    f"REAS :: SimilarUsers :: {reas_id} :: <Model prediction  results with purchase probability> {len(resultDF)}")
                return resultDF
            resultDF.drop(columns='Purchase_probability', inplace=True)
            return resultDF
    except Exception as e:
        logging.exception(
            f"REAS :: SimilarUsers :: {reas_id} :: Exception occurred while predicting purchase probability similar users {e}")
    return resultDF


def get_reference_customer_bought_product(referenceCustomers, extracted_df):
    reference_customers_bought_products = []
    for ref_customer in referenceCustomers:
        desired_row = extracted_df[extracted_df['reas_user_id'] == ref_customer]
        product_bought = desired_row['productsBought'].iloc[0]
        reference_customers_bought_products.append(product_bought)
    return reference_customers_bought_products


def remove_product_duplicates(df, extracted_df, transactionDF):
    purchase_probability = []
    for index, row in df.iterrows():
        seen_product = set()
        index_list = []
        scores = row['scores']
        products = row['products']
        referenceCustomers = row["referenceCustomers"]
        longevity = row['longevityList']
        attributes = row['attributes']
        for index, product in enumerate(products):
            if len(index_list) == 3:
                break
            if product not in seen_product:
                seen_product.add(product)
                index_list.append(index)
        if len(referenceCustomers) == 0:
            purchase_probability.append(calculate_popular_product_probability(row['products'], transactionDF))
        else:
            row['products'] = [products[i] for i in index_list]
            row["referenceCustomers"] = [referenceCustomers[i] for i in index_list]
            row['longevityList'] = [longevity[i] for i in index_list]
            row['attributes'] = [attributes[i] for i in index_list]
            row['scores'] = [scores[i] for i in index_list]
            referenceCustomers_bought_product = get_reference_customer_bought_product(referenceCustomers, extracted_df)
            purchase_probability.append(
                predict_purchase_probability_and_date_First_Buy(row['products'], referenceCustomers_bought_product))
    df['Purchase_probability'] = purchase_probability


def predict_purchase_probability_and_date_First_Buy(productList, reference_customers_bought_products):
    result = []
    for product in productList:
        count = reference_customers_bought_products.count(product)
        probability = count / len(reference_customers_bought_products)
        result.append(probability)
    return result


def calculate_popular_product_probability(recommended_products, transactionDF):
    result = []
    for recommended_produt in recommended_products:
        product_count = transactionDF['reas_product_id'].value_counts().get(recommended_produt, 0)
        total_rows = len(transactionDF)
        propability = product_count / total_rows
        result.append(propability)
    return result


def find_matching_ids(row, extracted_df):
    similarity_ids = row['Similarity ID']
    similarity_score = row['Similarity Score']
    matching_attributes = row['Matching Attributes']
    reas_ids = extracted_df['reas_user_id'].tolist()
    longivity = extracted_df['longevity'].tolist()
    products = extracted_df['productsBought'].tolist()
    new_similarity_id = []
    new_similarity_score = []
    new_matching_attributes = []
    longivity_list = []
    products_bought = []
    for index, id in enumerate(similarity_ids):
        id = str(id)
        if id in reas_ids:
            new_similarity_id.append(id)
            new_similarity_score.append(similarity_score[index])
            new_matching_attributes.append(matching_attributes[index])
            index = reas_ids.index(id)
            longivity_list.append(longivity[index])
            products_bought.append(products[index])

    return new_similarity_id, new_similarity_score, new_matching_attributes, products_bought, longivity_list


def update_missing_rows(predictionDF, transactionDF, data_dict):
    userDF = predictionDF.getDataset().getDataFrame()
    unique_column = predictionDF.getDataset().getUniqueColumn()
    updated_dict = data_dict.copy()
    user_id_list = [str(item) for item in userDF[unique_column].tolist()]
    ref_customer_list = data_dict['Similarity ID']
    dict_list = [str(item) for item in data_dict['ID']]
    popular_products = getpopularproducts(transactionDF)
    for index, userID in enumerate(user_id_list):
        if userID not in dict_list:
            updated_dict['ID'].append(userID)
            updated_dict['Similarity ID'].append([])
            updated_dict['Similarity Score'].append([])
            updated_dict['Matching Attributes'].append([{}])
            updated_dict['Products Bought'].append(popular_products)
            updated_dict['Longevity'].append([])
        if (len(ref_customer_list) > 0) and (len(ref_customer_list[index]) == 0):
            updated_dict['Products Bought'][index] = popular_products
    return updated_dict


def getpopularproducts(TransactionDataset: pd.DataFrame()):
    popular_recommendation_list = None
    if TransactionDataset.empty:
        logging.info(f"REAS :: No rows found for given Dataset :: EmptyDF")
        popularRecommendationDF = None
    try:
        logging.info(f"REAS :: PopularRecommendation :: <Model Training Initiated>")
        popularRecommendationDF = TransactionDataset[[Constants.PRODUCT_ID_COLUMN]]
        popularRecommendationDF = popularRecommendationDF.groupby(Constants.PRODUCT_ID_COLUMN).size().reset_index(
            name=Constants.FREQUENCY_COLUMN)
        popularRecommendationDF = popularRecommendationDF.sort_values(by=Constants.FREQUENCY_COLUMN, ascending=False,
                                                                      ignore_index=True)
        popularRecommendationDF = popularRecommendationDF.drop(columns=Constants.FREQUENCY_COLUMN,
                                                               axis=1)  # taking the frequency column
        popular_recommendation_list = popularRecommendationDF.iloc[:3]  # taking all rows
        if len(popularRecommendationDF) < 10:
            logging.info(f"REAS ::  <Insufficient Recommendations>")
        logging.info(f"REAS :: PopularRecommendation :: <Model Training Successful>")
        return popular_recommendation_list['reas_product_id'].tolist()
    except Exception as e:
        logging.exception(
            f"REAS :: PopularRecommendation :: <Training unsuccessful : Exception occurred> :: {e} ")
