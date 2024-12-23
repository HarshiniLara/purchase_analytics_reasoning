import pandas as pd
from src.PurchaseAnalytics.reas.recommendation.utils import Constants


class PopularProductsAnalyzer:
    def __init__(self):
        pass

    @staticmethod
    def __validate_data(data : pd.DataFrame):

        if data.empty:
            raise ValueError("Empty DataFrame can't be processed.")

        if 'reas_product_id' not in data.columns:
            raise ValueError("Invalid columns.'reas_product_id' columns is required.")

    @staticmethod
    def get_popular_products(transactions_df: pd.DataFrame, n_products: int) -> dict:
        """
        Get a list of popular products based on transactional data.

        Args:
        - transactions_df (pd.DataFrame): DataFrame containing transactional data.
        - n_products (int): Number of top products to return.

        Returns:
        - list: List of popular products based on purchase counts.
        """
        try:
            PopularProductsAnalyzer.__validate_data(transactions_df)

            products_count = transactions_df[Constants.PRODUCT_ID_COLUMN].value_counts().reset_index()
            products_count.columns = [Constants.PRODUCT_ID_COLUMN, Constants.PURCHASE_COUNTS]
            sorted_products = products_count.sort_values(by=Constants.PURCHASE_COUNTS, ascending=False)[
                Constants.PRODUCT_ID_COLUMN].tolist()
            response = {
                "status": "success",
                "code": 200,
                "message": "Request successful",
                "data": sorted_products[:n_products]
            }
            return response

        except ValueError as ve:

            return {
                "status": "error",
                "code": 400,
                "message": "Bad Request",
                "details": str(ve)
            }

        except Exception as e:
            return {
                "status": "error",
                "code": 500,
                "message": "Internal Server Error",
                "details": f"An unexpected error occurred: {str(e)}"
            }
