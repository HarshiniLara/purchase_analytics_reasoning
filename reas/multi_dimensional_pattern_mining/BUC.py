import pandas as pd
import time


class My_BUC:
    def __init__(self, feature_data: pd.DataFrame, min_support: int):
        self.df = feature_data
        self.min_support = min_support
        self.result = []

    def compute(self, feature):
        current_list = ['*' for i in range(len(feature))]
        self.BUC(0, len(feature), feature, current_list)

    def BUC(self, start_index, end_index, feature, current_list):
        for i in range(start_index, end_index):
            current_list[i] = feature[i]
            # print(current_list)
            x = [item for item in current_list if item != '*']
            # print(f"{x}")
            grouped_df = self.group_and_get_pattern(self.df, x)
            if not grouped_df.empty:
                self.BUC(i + 1, end_index, feature, current_list)
            current_list[i] = '*'

    def group_and_get_pattern(self, df, column_names):
        """
        """
        grouped_df = df.groupby(column_names).size().reset_index(name='Support')
        grouped_df = grouped_df[grouped_df['Support'] >= self.min_support]
        for index, row in grouped_df.iterrows():
            self.result.append((list(row[column_names].values), row['Support']))
        # print(f"grouped df \n {grouped_df}\n")
        return grouped_df

    def get_post_processed_results(self):

        result = []
        sorted_result = sorted(self.result, key=lambda x: len(x[0]), reverse=True)
        # print(sorted_result)
        for seq, support in sorted_result:
            # print(seq, support)
            if not any(all(item in result_seq for item in seq) for result_seq in result):
                # print(seq)
                result.append(seq)
        # print("self res", self.result)
        return result

    def convert_to_df(self):
        return pd.DataFrame(self.result, columns=['pattern', 'support'])


# data = [
#     [10, 'business', 'boston', 'middle'],
#     [20, 'professional', 'chicago', 'young'],
#     [30, 'business', 'chicago', 'middle'],
#     [40, 'education', 'atlanta', 'retired']]
#
# feature = ['user_id', "group", 'city', 'age']
# current_list = ['*' for i in range(len(feature))]
# df = pd.DataFrame(data, columns=feature)
# # print(df, "\n\n\n")
# min_support = 2
# BUC = My_BUC(df, min_support)
# BUC.compute(feature)
# print(f"result\n{BUC.convert_to_df()}")
# print(grouped_df)


# transaction_data = [[10, ['a', 'e', 'z', 'd']],
#                     [20, ['e', 'f', 'g', 'm']],
#                     [30, ['a', 'd', 'e', 'm']],
#                     [40, ['x', 'y', 'z', 'q']]]
#
# col_name = ['user_id', 'purchase_sequence']
# sequence_df = pd.DataFrame(transaction_data, columns=col_name)
#
# sequence_data = sequence_df['purchase_sequence'].tolist()
#
# ps = PrefixSpan(sequence_data, 2)
# sequence_df = ps.find_sequence_patterns()
# print(f"prefix span results\n{sequence_df}")
