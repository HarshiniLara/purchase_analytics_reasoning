"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   19/12/23

"""
import time
import tracemalloc
import logging
import numpy as np
import pandas as pd

from resources.handlers.tools import timeout
from src.PurchaseAnalytics.reas_new.core.algorithm.customized.purchase_probability import PurchaseProbability
from src.PurchaseAnalytics.reas_new.core.operations.metrics import Metrics

from src.PurchaseAnalytics.reas_new.core.utils import constants
from src.PurchaseAnalytics.reas_new.core.utils.constants import Recommendation_Feature
from src.PurchaseAnalytics.reas_new.core.utils.converter import create_evaluation_input, create_prediction_input
from src.PurchaseAnalytics.reas_new.core.utils.helper import get_memory_usage


def is_iterable(value):
    try:
        iter(value)
        return True
    except TypeError:
        return False


def predictor(*args, **kwargs):
    """
    Predict using the specified model.

    Args:
    *args: Variable length argument list.
    **kwargs: Arbitrary keyword arguments. 'constants.PREDICTION_INPUT' is expected.

    Returns:
    - Union[str, List[Dict[str, Union[int, List[int]]]]]: Model predictions or error message.
    """
    model_object = args[0]
    prediction_input = kwargs.get(constants.PREDICTION_INPUT)
    reference_customer = kwargs.get(constants.REFERENCE_CUSTOMER, False)
    if not model_object:
        return "No model set for inference"
    try:
        if reference_customer:
            return model_object.predict(prediction_input)

        model_predictions = model_object.predict(**kwargs)
        if isinstance(model_predictions, pd.DataFrame):
            model_predictions = model_predictions.to_dict(orient='records')
        else:
            reasoning_model = args[1]
            model_predictions = [
                {
                    constants.REAS_USER_ID_COLUMN: reas_user_id,
                    constants.REAS_RECOMMENDED_PRODUCT_LIST: recommended_products,
                    constants.REAS_PURCHASE_PROBABILITY: PurchaseProbability().predict(reasoning_model, reas_user_id, recommended_products),
                } for reas_user_id, recommended_products in zip(prediction_input.user_ids, model_predictions) if recommended_products is not None and is_iterable(recommended_products) and len(recommended_products) > 0
            ]
    except Exception as e:
        logging.exception(f"Exception in prediction - {e}")
        model_predictions = f'Error occurred during predictions: {e}'
    logging.info(f"Model predictions -- {model_predictions}")
    return model_predictions


@timeout(duration=constants.TIMEOUT, default_response='Model training exceeded time limit')
def trainer(model, category: str, model_name: str, **model_kwargs):
    """
    Train the specified model.

    Args:
    model: Model object.
    category (str): Type of recommendation algorithm.
    model_name (str): Name of the model.
    **model_kwargs: Arbitrary keyword arguments.

    Returns:
    dict: Model evaluation scores.
    """
    # Start tracking memory and training time
    tracemalloc.start()
    train_start_time = time.time()

    processed_input = model_kwargs.get('processed_input')
    splitted_input = model_kwargs.get('splitted_input')

    if category == Recommendation_Feature.FREQUENT_BUY.name:
        model_obj = model(recommendation_type=Recommendation_Feature.FREQUENT_BUY.name)
    elif category == Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name:
        model_obj = model(recommendation_type=Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name)
    else:
        model_obj = model()

    # Pr-process the data
    model_obj = model_obj.pre_process(processed_input=processed_input, splitted_input=splitted_input)

    # Train the model
    model = model_obj.train(**model_kwargs)

    # Get peak memory usage, stop tracking memory and time
    train_end_time = time.time()
    peak_memory = get_memory_usage()
    tracemalloc.stop()

    # Create prediction inputs
    prediction_input = create_prediction_input(model_kwargs.get(constants.SPLITTED_INPUT), category)

    # Start tracking prediction time
    pred_start_time = time.time()

    # Run predictions
    if model is None:
        raise Exception("Trained model object is None, can not predict for evaluation")

    prediction_output = model.predict(prediction_input=prediction_input)
    logging.info(f"\n\ncategory  - {category}  model name - {model_name}")
    logging.info(f"model predictions  - {prediction_output}\n\n")
    # Stop tracking prediction time
    pred_end_time = time.time()

    # Get evaluation inputs
    actual_product_ids, predicted_product_ids, length_of_products = create_evaluation_input(
        model_kwargs.get(constants.SPLITTED_INPUT), prediction_output, category)

    if predicted_product_ids is None or len(predicted_product_ids) != len(actual_product_ids):
        length = len(actual_product_ids)
        predicted_product_ids = [[] for _ in range(length)]

        # Get evaluation scores
    model_info = get_evaluation_scores(time_taken_for_training=round(train_end_time - train_start_time, 4),
                                       time_taken_for_prediction=round(pred_end_time - pred_start_time, 4),
                                       peak_memory=peak_memory, type_algorithm=category, model_name=model_name,
                                       tested_df=pd.DataFrame(
                                           {
                                               constants.REAS_PRODUCT_ID_COLUMN: actual_product_ids,
                                               constants.REAS_PREDICTED_PRODUCT_ID_COLUMN: predicted_product_ids
                                           }
                                       ), length_of_products=length_of_products)

    model_info[constants.MODEL_OBJECT] = model

    return model_info


def evaluator(type_algorithm, model_name, tested_df, length_of_products):
    """
    Calculates evaluation scores for different recommendation algorithms.

    Args:
    type_algorithm (str): Type of recommendation algorithm.
    model_name (str): Name of the model.
    tested_df (pd.DataFrame): DataFrame containing tested data.
    length_of_products (int): Length of products.

    Returns:
    dict: Dictionary containing evaluation scores.
    """
    metrics = Metrics()
    # Calculate metrics for First_Buy or NB type algorithms
    if type_algorithm in [Recommendation_Feature.FIRST_BUY.name, Recommendation_Feature.NEXT_BUY.name]:
        overall_accuracy = metrics.calculate_accuracy(tested_df)
        actual_list = tested_df[constants.REAS_PRODUCT_ID_COLUMN].tolist()
        predicted_list = tested_df[constants.REAS_PREDICTED_PRODUCT_ID_COLUMN].tolist()
        ndcg_list = [metrics.ndcg_at_k(actual, predicted[:3], k=len(predicted[:3]))
                     for actual, predicted in zip(actual_list, predicted_list)
                     if len(predicted) > 0]
        if not ndcg_list:
            ndcg_list = [0]
        average_ndcg = np.mean(ndcg_list)
        coverage = metrics.calculate_coverage(tested_df, length_of_products)
        output_dict = {
            constants.MODEL: model_name,
            constants.SCORE_INFO: {
                constants.ACCURACY: overall_accuracy,
                constants.NDCG: average_ndcg,
                constants.COVERAGE: coverage
            }
        }

    # Calculate metrics for CWBAB or FB type algorithms
    elif type_algorithm in [Recommendation_Feature.CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT.name,
                            Recommendation_Feature.FREQUENT_BUY.name]:
        actual_list = tested_df[constants.REAS_PRODUCT_ID_COLUMN].tolist()
        predicted_list = tested_df[constants.REAS_PREDICTED_PRODUCT_ID_COLUMN].tolist()
        precision_list = [metrics.precision_at_k(actual, predicted[:3], k=len(predicted[:3]))
                          for actual, predicted in zip(actual_list, predicted_list)
                          if len(predicted) > 0]
        if not precision_list:
            precision_list = [0]
        precision = np.mean(precision_list)
        recall_list = [metrics.recall_at_k(actual, predicted[:3], k=len(predicted[:3]))
                       for actual, predicted in zip(actual_list, predicted_list)
                       if len(predicted) > 0]
        if not recall_list:
            recall_list = [0]
        recall = np.mean(recall_list)
        coverage = metrics.calculate_coverage(tested_df, length_of_products)
        ndcg_list = [metrics.ndcg_at_k(actual, predicted[:3], k=len(predicted[:3]))
                     for actual, predicted in zip(actual_list, predicted_list)
                     if len(predicted) > 0]
        if not ndcg_list:
            ndcg_list = [0]
        average_ndcg = np.mean(ndcg_list)
        output_dict = {
            constants.MODEL: model_name,
            constants.SCORE_INFO: {
                constants.PRECISION: precision,
                constants.RECALL: recall,
                constants.COVERAGE: coverage,
                constants.NDCG: average_ndcg
            }
        }
    else:
        raise ValueError("Invalid type_algorithm specified")
    return output_dict


def get_evaluation_scores(time_taken_for_training: float = 1.0, time_taken_for_prediction: float = 1.0,
                          peak_memory: float = 1.0, **evaluation_kwargs) -> dict:
    """
    Get evaluation scores for a model.

    Args:
    time_taken_for_training (float): Time taken for training.
    time_taken_for_prediction (float): Time taken for prediction.
    peak_memory (float): Peak memory usage.
    **evaluation_kwargs: Arbitrary keyword arguments.

    Returns:
    dict: Model evaluation scores.
    """
    model_info = evaluator(**evaluation_kwargs)
    model_info[constants.STATS] = {
        'time_taken_for_training': time_taken_for_training,
        'time_taken_for_prediction': time_taken_for_prediction,
        'peak_memory': peak_memory
    }
    return model_info
