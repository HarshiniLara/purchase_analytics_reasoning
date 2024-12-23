"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   10/02/23

"""
import logging
import pandas as pd


def product_bought_extractor(transactionDataset: pd.DataFrame, useranalysisDF):
    logging.info(f"REAS :: SimilarUsers :: ProductBoughtExtractor :: <Initiated>")
    if not transactionDataset.empty:
        transactionDataset['reas_timestamp'] = pd.to_datetime(
            transactionDataset['reas_timestamp'])  # Convert to datetime
        transactionDataset.sort_values(by=['reas_user_id', 'reas_timestamp'], inplace=True)
        new_df = transactionDataset.groupby('reas_user_id').agg({'reas_product_id': 'first'}).reset_index()
        new_df.rename(columns={'reas_product_id': 'productsBought'}, inplace=True)
        result_df = pd.merge(new_df, useranalysisDF, on='reas_user_id')
        result_df['productsBought'] = result_df['productsBought'].apply(lambda x: [x])
        logging.info(f"REAS :: SimilarUsers :: ProductBoughtExtractor :: <successfully extracted>")
        return result_df


def get_matching_attributes(userDF, PredictionDF, neighbors):
    pass
