import time

import pandas as pd
import logging
import multiprocessing as mp

import psutil

from src.PurchaseAnalytics.reas.recommendation.utils import Constants


def remove_unwanted_columns(user_id, map, user_attributes, reference_df):
    try:
        for key, value in map.items():
            if value['isValid'] is not True and key != "reas_user_id":
                del user_attributes[key]
                reference_df.drop(columns=[key])
    except Exception as e:
        logging.info(f"exception while removing unwanted columns in reference df for  user id : {user_id} , Exception "
                     f":: {e}")


def get_result(user_id, description_map, user_attributes, product, reference_df):
    logging.info(f"reference customer extraction started for user id : {user_id}")
    remove_unwanted_columns(user_id, description_map, user_attributes, reference_df)
    logging.info(f"successfully removed unwanted columns in reference df for  user id : {user_id}")
    return {
        "product_id": product,
        "reference_customer": get_ref_customer_list(user_id, user_attributes, reference_df)
    }


def get_ref_customer_list(user_id, userDF_dict, reference_df):
    try:
        ref_customer_list, matching_attribute_list, scores_list = get_matching_attributes(userDF_dict, reference_df)
        logging.info(f"matching attributes extraction completed for  user id : {user_id} ")
        reference_customer_list = []
        for index, ref_customer in enumerate(ref_customer_list):
            ref_customer_dict = {
                "user_id": ref_customer,
                "score": scores_list[index],
                "reasoning": matching_attribute_list[index]
            }

            reference_customer_list.append(ref_customer_dict)
        sorted_list = sorted(reference_customer_list, key=lambda x: x['score'], reverse=True)
        final_result = sorted_list[:3]
        return final_result
    except Exception as e:
        logging.info(f"exception while forming reference customer list for  user id : {user_id} , Exception "
                     f":: {e}")
    return None


def get_matching_attributes(user_attributes, reference_df):
    df_dict = reference_df.set_index('reas_user_id').T.to_dict()
    ref_customer_list = []
    matching_attribute_list = []
    scores_list = []
    for key, value in df_dict.items():
        refrence_matching_attr_dict = value['attributes']
        matching_attr_dict = {}
        count = 0
        ref_customer = key
        for key, value in user_attributes.items():
            if refrence_matching_attr_dict[key] == value and value != "0":
                matching_attr_dict[key] = value
                count = count + 1
        if count > 0:
            ref_customer_list.append(ref_customer)
            matching_attribute_list.append(matching_attr_dict)
            scores_list.append(count)
    return ref_customer_list, matching_attribute_list, scores_list


def get_reference_customer(description_map: dict, input_dict: dict) -> list:
    result = []
    keys_to_check = ["user_id", "recommended_products", "user_attributes", "fields", "reference_customers"]
    for key in keys_to_check:
        if key not in input_dict:
            logging.exception(
                f"REAS ::Exception in  Reference customer prediction Exception -- key ' {key} ' not found in input dictionary")
            return result
    user_id = input_dict['user_id']
    recommended_products = input_dict['recommended_products']
    user_attributes = input_dict['user_attributes']
    fields = input_dict['fields']
    result_user_attribute = {field: user_attributes for field, user_attributes in zip(fields, user_attributes)}
    if len(fields) == 0:
        return result
    fields.pop(0)
    reference_customers = input_dict['reference_customers']
    for outer_index, items in enumerate(reference_customers):
        if 'longevity' not in items or 'attributes' not in items:
            logging.exception(
                f"REAS ::Exception in  Reference customer prediction Exception - reference customer datas are "
                f"insufficient")
            return result
        longevity = items['longevity']
        customer_id_list = []
        attribute_list = []
        df = pd.DataFrame()
        for inner_index, attributes in enumerate(items['attributes']):
            customer_id_list.append(attributes.pop(0))
            result_user_attribute = {field: attributes for field, attributes in zip(fields, attributes)}
            attribute_list.append(result_user_attribute)
        df['reas_user_id'] = customer_id_list
        df['attributes'] = attribute_list
        df['longivity'] = longevity
        result.append(
            get_result(user_id, description_map, result_user_attribute, recommended_products[outer_index], df))
    return result


# NEXT BUY SINGLE PREDICTION ---- Start

def get_next_purchase_product(purchase_list, reference_customerDF):
    """
        NEXT BUY SINGLE PREDICTION
        This method AND get_next_product() is used for predicting next product FOR SINGLE USER
    """
    logging.info(f"REAS :: ModifiedPrefixSpan LOGGER :: ModifiedPrefixSpan prediction input :: {purchase_list}")
    df = pd.DataFrame(reference_customerDF)
    df['frequency'] = df['usersList'].apply(len)
    df_sorted = df.sort_values(by='frequency', ascending=False)
    length = len(purchase_list)
    for outer_index in range(length):
        current_purchase_list = purchase_list[outer_index:length]
        returned_purchase_list, product = get_next_product(current_purchase_list, df_sorted)
        if returned_purchase_list is not None:
            for index, row in df.iterrows():
                if row['pattern'] == returned_purchase_list:
                    logging.info(
                        f"REAS :: ModifiedPrefixSpan LOGGER :: ModifiedPrefixSpan prediction results for input : {purchase_list} is :: {product}")
                    return {
                        "product": product,
                        "reference_customers": row['usersList'],
                        "longevity_list": row['longevityList']
                    }
    logging.info(
        f"REAS :: ModifiedPrefixSpan LOGGER :: ModifiedPrefixSpan prediction results for input : {purchase_list} is :: None")
    return None


def get_next_product(purchase_list, product_df):
    for index, row in product_df.iterrows():
        product_list = row['pattern']
        if all(elem in product_list for elem in purchase_list):
            next_product = sequence_is_present(purchase_list, product_list)
            if next_product != -1:
                return product_list, next_product
    return None, None


# NEXT BUY SINGLE PREDICTION ---- End


# NEXT BUY Bulk PREDICTION ---- Start
def predict_next_buy(reas_id,
                     transaction_df_input,
                     patterns_with_ref_customer,
                     column_names, is_reference_customer=True):
    """
    NEXT BUY BULK PREDICTION
    this method and
         > next_buy_bulk_predict_with_reference_customer()
         > get_next_purchase_product_with_reference_customer()
         > get_next_product_with_reference_customer()
         the above methods are used for bulk prediction
    """

    result = {
        "next_buy_results": None,
        "column_names": {
            "user_column": column_names["user_column"],
            "product_column": column_names["product_column"],
            "product_sequence_column": column_names['product_sequence_column'],
            "next_buy_product_column": Constants.NEXT_BUY_COLUMN_NAME,
            "reference_customers_column": Constants.REFERENCE_CUSTOMERS_COLUMN,
            "longevity_column_name": Constants.LONGEVITY_COLUMN_NAME
        }
    }
    try:

        user_column = column_names["user_column"]
        product_sequence_column = column_names['product_sequence_column']
        transaction_df: pd.DataFrame = transaction_df_input.copy()
        user_id_list = transaction_df[user_column].tolist()
        purchase_list = transaction_df[product_sequence_column].tolist()
        start = time.time()
        next_buy_results = next_buy_bulk_predict_with_reference_customer(user_id_list, purchase_list,
                                                                         patterns_with_ref_customer,
                                                                         is_reference_customer)
        end = time.time()
        logging.info(
            f"Next Buy bulk prediction started for reas_id :: {reas_id} transaction df shape :: {transaction_df_input.shape} pattern df shape :: {patterns_with_ref_customer.shape} Total time taken :: {end - start}")
        next_buy_result_df = pd.merge(transaction_df, next_buy_results, on=user_column, how='left')
        result['next_buy_results'] = next_buy_result_df
    except Exception as e:
        logging.exception(f"Exception in Next Buy bulk prediction for id - {reas_id}  exception :: {e}")
    return result


def next_buy_bulk_predict_with_reference_customer(user_id_list, purchase_list, reference_customerDF,
                                                  is_reference_customer):
    args = []
    for index in range(len(purchase_list)):
        args.append((user_id_list[index], purchase_list[index], reference_customerDF))
    with mp.Pool() as pool:
        if is_reference_customer:
            results = pool.starmap(get_next_purchase_product_with_reference_customer, args)
        else:
            results = pool.starmap(get_next_purchase_product_without_reference_customer, args)
    return pd.DataFrame(results)


def get_next_purchase_product_with_reference_customer(user_id, purchase_list, reference_customerDF):
    if reference_customerDF is None or len(reference_customerDF) == 0:
        return None
    reference_customerDF = pd.DataFrame(reference_customerDF)
    reference_customerDF['frequency'] = reference_customerDF['usersList'].apply(len)
    reference_customerDF.sort_values(by='frequency', ascending=False, inplace=True)
    length = len(purchase_list)
    product = 0
    ref_customer_list = []
    longivity_list = []
    for outer_index in range(length):
        current_purchase_list = purchase_list[outer_index:length]
        product_id, ref_customer, longivity = get_next_product_with_reference_customer(current_purchase_list,
                                                                                       reference_customerDF)
        if product_id != 0:
            product = product_id
            ref_customer_list = ref_customer
            longivity_list = longivity
    result = {
        'reas_user_id': user_id,
        "next_buy_product": product,
        'ref_customer': ref_customer_list,
        'longivity': longivity_list
    }
    return result


def get_next_purchase_product_without_reference_customer(user_id, purchase_list, patterns_df):
    if patterns_df is None or len(patterns_df) == 0:
        return None
    patterns_df = pd.DataFrame(patterns_df)
    patterns_df.sort_values(by='freq', ascending=False, inplace=True)
    length = len(purchase_list)
    product = 0
    for outer_index in range(length):
        current_purchase_list = purchase_list[outer_index:length]
        product_id = get_next_product_without_reference_customer(current_purchase_list,
                                                                 patterns_df)
        if product_id != 0:
            product = product_id
    result = {
        'reas_user_id': user_id,
        "next_buy_product": product
    }
    return result


def get_next_product_with_reference_customer(purchase_list, product_df):
    for index, row in product_df.iterrows():
        pattern = row['pattern']
        ref_customer = row['usersList']
        longivity = row['longevityList']
        next_product = sequence_is_present(purchase_list, pattern)
        if next_product != -1:
            return next_product, ref_customer, longivity
    return 0, None, None


def get_next_product_without_reference_customer(purchase_list, product_df):
    for index, row in product_df.iterrows():
        pattern = row['items']
        next_product = sequence_is_present(purchase_list, pattern)
        if next_product != -1:
            return next_product
    return 0


# NEXT BUY Bulk PREDICTION ---- End


# NEXT BUY Common ---- Start

def sequence_is_present(purchase_list, pattern):
    pattern_str = ','.join(map(str, purchase_list))
    reference_pattern_str = ','.join(map(str, pattern))
    index = reference_pattern_str.find(pattern_str)
    end_index = index + len(pattern_str)
    if index != -1 and end_index != len(reference_pattern_str):
        end_index += 1
        start_index = end_index
        while end_index < len(reference_pattern_str) and reference_pattern_str[end_index] != ',':
            end_index += 1
        return int(reference_pattern_str[start_index:end_index])
    return -1
