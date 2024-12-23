from src.PurchaseAnalytics.reas.recommendation_segmentation.engine.reas_segmentation_engine import RecommendationSegmentationEngine
import pandas as pd

# data = pd.read_parquet('/Users/deepan-11678/Downloads/test.parquet').to_csv('/Users/deepan-11678/Downloads/test.csv')
input = pd.read_csv('/Users/deepan-11678/Downloads/test.csv')
result = RecommendationSegmentationEngine.get_product_analysis_info(input)
print(result)
