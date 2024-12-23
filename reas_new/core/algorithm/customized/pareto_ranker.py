import numpy as np


class ParetoOptimality:

    def __init__(self, data_points, weights=None):
        self.original_pareto_front = None
        self.data_points = data_points
        self.weights = weights

    @staticmethod
    def is_dominated(x, y, weights=None):

        """ Determine if point x dominates point y using weights for prioritization of objectives. """

        if weights is None:
            return all(x[i] <= y[i] for i in range(len(x))) and any(x[i] < y[i] for i in range(len(x)))
        else:
            return all(wi * xi <= wi * yi for xi, yi, wi in zip(x, y, weights)) and any(
                wi * xi < wi * yi for xi, yi, wi in zip(x, y, weights))

    def normalize_pareto_front(self, pareto_front):

        """ Normalize the Pareto front using min-max normalization. """

        min_vals = np.min(pareto_front, axis=0)
        max_vals = np.max(pareto_front, axis=0)
        return (pareto_front - min_vals) / (max_vals - min_vals)

    def find_pareto_front(self):

        """ Find the Pareto front in the set of data points and rank them based on weighted sum. """

        pareto_front = []
        original_indices = []
        datapoint_iterables = self.normalize_pareto_front(np.array(self.data_points)).tolist()

        for i, point in enumerate(datapoint_iterables):
            pareto_front = [p for p in pareto_front if not self.is_dominated(p, point, self.weights)]
            if not any(self.is_dominated(point, p, self.weights) for p in pareto_front):
                pareto_front.append(point)
                original_indices.append(i)

        self.original_pareto_front = [self.data_points[i] for i in original_indices]

        if self.weights is not None:
            # Normalize weights
            norm_weights = np.array(self.weights) / np.sum(self.weights)

            # Multiply the normalized Pareto front's values with the respective objective's weight
            pareto_front = np.multiply(pareto_front, norm_weights)

            # Calculate the weighted sum for each datapoint
            weighted_sum = [np.dot(point, norm_weights) for point in pareto_front]

            # Sort based on the weighted sum of each datapoint
            sorted_indices = np.argsort(weighted_sum)[::-1]
            self.original_pareto_front = [self.original_pareto_front[i] for i in sorted_indices]

        return self.original_pareto_front


# class ModelRanker:
#     def __init__(self, evaluation_metrics):
#         self.evaluation_metrics = evaluation_metrics
#         self.best_model_info = None
#
#     def get_best_model(self):
#         """
#         Calculates aggregated scores for NextBuy recommendation algorithms.
#
#         Args:
#         models (dict): Dictionary containing models and their scores.
#
#         Returns:
#         dict: Dictionary containing aggregated scores.
#         """
#         scores = []
#         model_references = []
#         for score in self.evaluation_metrics['models']:
#             accuracy = score['score_info'].get('accuracy', 0)
#             coverage = score['score_info'].get('coverage', 0)
#             ndcg_at_k = score['score_info'].get('ndcg', 0)
#             stats_values = [1 / (float(val) + 0.0001) for val in score['stats'].values()]
#             # stats_values = [1 / (float(val) + 0.0001) for val in score[constants.STATS].values()]
#
#             # Combine all the metrics into one list for each model
#             combined_metrics = [accuracy, coverage, ndcg_at_k] + stats_values
#             scores.append(combined_metrics)
#             model_references.append(score)
#         print(model_references)
#
#         # Use ParetoOptimality to find and rank the Pareto front
#         pareto_optimizer = ParetoOptimality(data_points=scores, weights=[1, 1, 1, 1, 1])
#         pareto_front = pareto_optimizer.find_pareto_front()
#
#         # Retrieve the best model based on the Pareto front
#         best_model_index = scores.index(pareto_front[0])
#         best_model = model_references[best_model_index]
#
#         self.best_model_info = {
#             'model_name': best_model['model'],
#             'model_object': best_model['model_object'],
#             'model_score': abs(sum(pareto_front[0])),
#             'score_info': best_model['score_info'],
#             'stats': best_model['stats']
#         }
#
#         return self.best_model_info
#
#
# # Example data to test the implementation
# evaluation_metrics = {
#     'models': [
#         {
#             'model': 'Model_A',
#             'score_info': {'accuracy': 0.3, 'coverage': 0.3, 'ndcg': 0.7},
#             'stats': {'runtime': 100, 'memory': 256},
#             'model_object': 'Object_A'
#         },
#         {
#             'model': 'Model_B',
#             'score_info': {'accuracy': 0.6, 'coverage': 0.5, 'ndcg': 0.1},
#             'stats': {'runtime': 100, 'memory': 256},
#             'model_object': 'Object_B'
#         },
#         {
#             'model': 'Model_C',
#             'score_info': {'accuracy': 0.75, 'coverage': 0.6, 'ndcg': 0.65},
#             'stats': {'runtime': 90, 'memory': 128},
#             'model_object': 'Object_C'
#         },
#         {
#             'model': 'Model_D',
#             'score_info': {'accuracy': 0.85, 'coverage': 0.085, 'ndcg': 0.75},
#             'stats': {'runtime': 950, 'memory': 128},
#             'model_object': 'Object_D'
#         }
#     ]
# }
#
# # Instantiate the ModelRanker and find the best model
# model_ranker = ModelRanker(evaluation_metrics=evaluation_metrics)
# best_model_info = model_ranker.get_best_model()
#
# # Output the best model information
# print("Best Model Information:")
# print(f"Model Name: {best_model_info['model_name']}")
# print(f"Model Object: {best_model_info['model_object']}")
# print(f"Model Score: {best_model_info['model_score']}")
# print(f"Score Info: {best_model_info['score_info']}")
# print(f"Stats: {best_model_info['stats']}")
