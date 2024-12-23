import logging

from src.PurchaseAnalytics.reas_new.core.data.prediction_input import PredictionInput
from src.PurchaseAnalytics.reas_new.core.utils import constants


class PurchaseProbability:
    def __init__(self):
        self.user_weight = constants.USER_WEIGHT
        self.product_weight = constants.PRODUCT_WEIGHT
        self.product_choice_weight = constants.PRODUCT_CHOICE_WEIGHT
        self.trending_weight = constants.TRENDING_WEIGHT

    def predict(self, reasoning_model=None, reas_user_id=None, recommended_products=None):
        """
        calculate purchase probability using reasoning model.

        Args:
            reasoning_model (object): trained reasoning model object.
            reas_user_id (int): The user ID for which the recommendations are to be made.
            recommended_products (list): A list of products to be recommended.

        Returns:
            list: calculated purchase probability list

        Raises:
            ValueError: If any of the required parameters are None or if they are of the wrong type.
            and returns empty purchase probability list.
        """
        try:
            if reasoning_model is None:
                raise ValueError("reasoning_model cannot be None")
            if reas_user_id is None:
                raise ValueError("reas_user_id cannot be None")
            if recommended_products is None:
                raise ValueError("recommended_products cannot be None")

            prediction_input = PredictionInput()
            prediction_input.set_user_id([reas_user_id])
            prediction_input.set_recommended_products([recommended_products])
            reasoning_finder_results = reasoning_model.predict(prediction_input)
            reasoning_finder_results = reasoning_finder_results.to_dict(orient='records')
            results = []
            for item in reasoning_finder_results:
                item = item['metrics']
                user_score = item[constants.USER_SCORE_BASED_ON_TRANSACTION]/100
                product_score = item[constants.PRODUCT_SCORE_BASED_ON_TRANSACTION]/100
                product_choice_score = item[constants.PRODUCT_CHOICE_SCORE]/100
                trending_score = item[constants.TRENDING_SCORE_OF_THE_PRODUCT]/100
                results.append(
                    self.calculate_purchase_probability(user_score, product_score, product_choice_score, trending_score))
            return results
        except Exception as e:
            logging.exception(f"Purchase Probability : exception : {e}")
            if recommended_products is not None and len(recommended_products) > 0:
                length = len(recommended_products)
                return [1/length for _ in range(length)]
            return []

    def calculate_purchase_probability(self, user_score=0.0, product_score=0.0, product_choice_score=0.0, trending_score=0.0) -> int:
        return int(((self.user_weight * user_score) + (self.product_weight * product_score) + (
                self.product_choice_weight * product_choice_score) + (self.trending_weight * trending_score)) * 100)


