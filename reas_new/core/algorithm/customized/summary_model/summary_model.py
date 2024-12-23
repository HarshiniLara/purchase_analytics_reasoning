from datetime import datetime
import re
import sys
import os


sys.path.insert(0,os.path.abspath("/Users/har-pt7713/Documents/PurchaseAnalytics/"))

from reas_new.core.algorithm.abstract import Abstract
from reas_new.core.algorithm.customized.summary_model.summary_input import SummaryInput
from reas_new.core.algorithm.customized.summary_model.summary_model_predict import \
    SummaryModelPredict
from reas_new.core.utils import constants
from reas_new.core.utils.converter import InputProcessor
from reas_new.core.utils.logger import ReasLogger
from reas_new.core.data.output import Output, ModelInfo
from reas_new.core.data.prediction_input import PredictionInput

logger = ReasLogger("SummaryGenerator")

class SummaryGenerator(Abstract):

    def __init__(self):
        super().__init__()
        self.product_count_map = {}

    def train(self, processed_input: InputProcessor):
        transaction_df = processed_input.get_transaction().get_transaction_data().get_dataset()
        self.product_count_map = transaction_df.groupby('reas_product_id').size().to_dict()
        return self

    def retrain(self, *args):
        pass

    def predict(
            self,
            training_output: Output,
            prediction_input: PredictionInput
    ):
        try:
            # Getting data from prediction input
            user_ids: list[str] = prediction_input.get_user_id()
            recommended_products: list[list[str]] = prediction_input.get_recommended_products()
            last_purchased_product: list[str] = prediction_input.get_last_buy_id()
            purchase_probability: list[list[int]] = prediction_input.get_purchase_probabilities()
            purchase_sequence: list[list[str]] = prediction_input.get_purchase_sequence()
            modules: dict[str, str] = prediction_input.get_modules()
            col_mapping: dict[str, str] = prediction_input.get_col_mapping()

            # Setting values for summary input
            summary_input = SummaryInput()
            summary_input.set_user_ids(user_ids=user_ids)
            summary_input.set_recommended_products(recommended_products=recommended_products)
            summary_input.set_last_purchased_product(last_purchased_product=last_purchased_product)
            summary_input.set_purchase_probability(purchase_probability=purchase_probability)
            summary_input.set_modules(modules = modules)

            category_name = prediction_input.get_summary_category()

            if category_name == 'NEXT_BUY':
                summary_input.set_category_type(category_type=category_name)
                model_info: ModelInfo = training_output.get_multi_model_name()['NEXT_BUY']
                model_name: str = model_info.model_name
                model_obj = model_info.model_object
                print("model name for next buy - ", model_name)

                if model_name == 'SUBSEQ':
                    summary_input.set_model_name(model_name=model_name)
                    recommended_product_with_score: list = []
                    for i in purchase_sequence:
                        prediction_results: dict = model_obj.model.predict_k_with_weights(i, 5)
                        recommended_product_with_score.append(prediction_results)
                    summary_input.set_recommended_product_with_score(
                        recommended_product_with_score=recommended_product_with_score)
                    print(f" subseq k with weights - {recommended_product_with_score}")

                elif model_name == 'DIN':
                    summary_input.set_model_name(model_name=model_name)
                    predictions = model_obj.predict(prediction_input=prediction_input)
                    recommended_product_with_score = model_obj.predict_with_probability(user_ids=user_ids,
                                                                                        recommendations=predictions)
                    summary_input.set_recommended_product_with_score(
                        recommended_product_with_score=recommended_product_with_score)
                else:
                    raise Exception(f"unknown model name - {model_name} for summary prediction")

            if category_name in ['FREQUENT_BUY', 'CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT']:
                summary_input.set_category_type(category_type=category_name)
                model_info: ModelInfo = training_output.get_multi_model_name()[
                    'FREQUENT_BUY'] if category_name == 'FREQUENT_BUY' else training_output.get_multi_model_name()[
                    'CUSTOMER_WHO_BOUGHT_ALSO_BOUGHT']
                model_name: str = model_info.model_name
                model_obj = model_info.model_object
                print("model name for next buy - ", model_name)

                if model_name in ['PIXIE_FB', 'PIXIE_CWBAB']:
                    summary_input.set_model_name(model_name=model_name)
                    model_obj.predict(prediction_input=prediction_input)
                    pixie_summary_results = model_obj.summary_results
                    top_recommended_product_count = []
                    for score_dict in pixie_summary_results:
                        top_recommended_product_count.append(list(score_dict.values()))
                    print(f"model_obj.recommendation_nodes - {pixie_summary_results}")
                    summary_input.set_recommended_products_with_count(
                        recommended_products_with_count=pixie_summary_results)
                    summary_input.set_top_recommended_product_count(
                        top_recommended_product_count=top_recommended_product_count)

                elif model_name in ['TRANSACTION_CO_MATRIX', 'USER_CO_MATRIX']:
                    summary_input.set_model_name(model_name=model_name)
                    model_results = model_obj.predict(prediction_input=prediction_input, copurchase_freq_required=True,
                                                      is_product_row_required=True)
                    print(f"model results with score - {model_results}")
                    top_k_products_count: list = []
                    recommended_product_with_count: list = []
                    for a, b in model_results:
                        recommended_product_with_count.append(a)
                        top_k_products_count.append(b)
                    summary_input.set_recommended_products_with_count(
                        recommended_products_with_count=recommended_product_with_count)
                    summary_input.set_top_recommended_product_count(top_recommended_product_count=top_k_products_count)
                else:
                    raise Exception("unknown model name for summary prediction")

            if category_name == 'FIRST_BUY':
                model_info: ModelInfo = training_output.get_multi_model_name()['REFERENCE_CUSTOMER']
                model_obj = model_info.model_object
                reference_customer_results = model_obj.predict(prediction_input=prediction_input)
                converted_purchase_probability = []
                for sub_list in purchase_probability:
                    for item in sub_list:
                        converted_purchase_probability.append(item)
                for idx, result in enumerate(reference_customer_results):
                    result['purchase_probability'] = converted_purchase_probability[idx]
                    result['product_count_in_total_transaction'] = self.product_count_map[result['reas_product_id']]
                summary_model = SummaryModelPredict()
                fb_summary_results = summary_model.get_summary_FB(summary_input=reference_customer_results, col_mapping=col_mapping)
                return fb_summary_results
            if category_name == "RE_BUY":
                output_with_reasons = []

                def find_number_before_hash(input_str):
                    # Regex to find the number or sequence before the # symbol
                    match = re.search(r'[\d\[\],\s]+(?=#)', input_str)

                    if match:
                        extracted_value = match.group(
                            0).strip()  # Get the matched part and strip any surrounding whitespace

                        if extracted_value.startswith('['):
                            # If the match is a list, use eval to convert to a list
                            result = eval(extracted_value)
                        else:
                            # If it's a single number, enclose it in a list
                            result = [int(extracted_value)]

                        return str(result)
                    else:
                        return []  # Return an empty list if no match is found

                user_ids = prediction_input.get_user_id()
                recommended_products_list = prediction_input.get_recommended_products()
                nextbuy_times_list = prediction_input.get_next_buy_time()
                static_keys_list = prediction_input.get_static_key()
                dynamic_keys_list = prediction_input.get_dynamic_key()
                counts_list = prediction_input.get_count()

                summary_model = SummaryModelPredict()

                for index in range(len(user_ids)):
                    user_id = user_ids[index]
                    for index_products in range(len(recommended_products_list[index])):
                        recommended_product = recommended_products_list[index][index_products]
                        nextbuy_time = nextbuy_times_list[index][index_products]
                        static_key = static_keys_list[index][index_products]
                        dynamic_key = dynamic_keys_list[index][index_products]
                        count = counts_list[index][index_products]

                        nextbuy_time = datetime.fromtimestamp(int(nextbuy_time) / 1000).strftime('%Y-%m-%d')
                        pattern_type = "Perfect Pattern"
                        if static_key == "main-text19":
                            pattern_type = "Sequential Pattern"
                        intervals = find_number_before_hash(dynamic_key)

                        prompt_input = {
                            "user": user_id,
                            "recommended_product": recommended_product,
                            'nextBuyTime': nextbuy_time,
                            'Intervals': intervals,
                            'Pattern_Type': pattern_type,
                            'count': count, 
                            "modules": modules
                        }                    
                        output_with_reasons.append(summary_model.get_rebuy_summary(prompt_input=prompt_input))

                return output_with_reasons
            summary_model = SummaryModelPredict()
            results = summary_model.get_summary(input_data=summary_input)
            return results
        except Exception as e:
            logger.exception(f"exception while Summary prediction : exception - {e}")
            return str(e)

    def pre_process(self):
        pass




   