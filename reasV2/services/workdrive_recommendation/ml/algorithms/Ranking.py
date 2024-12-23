import pandas as pd

from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.Repeat import Light_Repeat_Constants
from src.PurchaseAnalytics.reasV2.services.workdrive_recommendation.ml.algorithms.Trending import Trending_Constants


def find_repeat_score(hour_of_day, hour_list, decay=0.9):
    start = 0
    end = len(hour_list) - 1
    score_prior = 0
    score_subsequent = 0
    while start <= hour_of_day:
        score_prior = hour_list[start] * decay + (1 - decay) * score_prior
        start += 1
    while end >= hour_of_day:
        score_subsequent = hour_list[end] * decay + (1 - decay) * score_subsequent
        end -= 1
    return score_prior + score_subsequent


def rank_repeat(df: pd.DataFrame, hour):
    df[Light_Repeat_Constants.HOURS_SCORE] = df[Light_Repeat_Constants.HOURS_COLUMN].apply(
        lambda x: find_repeat_score(hour, x))
    df = df.sort_values([Light_Repeat_Constants.NEXT_BUY_TIME, Light_Repeat_Constants.HOURS_SCORE],
                        ascending=[True, False])
    df[Light_Repeat_Constants.CODE] = Light_Repeat_Constants.PERSONAL_REPEAT_CODE
    df.rename(columns={Light_Repeat_Constants.FILE: Light_Repeat_Constants.FILE_ID_SMALL},inplace=True)
    return df[[Light_Repeat_Constants.FILE_ID_SMALL, Light_Repeat_Constants.CODE]].to_dict(orient=Light_Repeat_Constants.RECORDS)


def rank_trending(personal_trending, community_trending):
    if len(community_trending) != 0:
        max_weight = community_trending[Trending_Constants.COMMUNITY_WEIGHT].max()
        personal_trending[Trending_Constants.COMMUNITY_WEIGHT] = len(personal_trending) * [max_weight]
    if not community_trending.empty:
        trending_df = pd.concat([personal_trending, community_trending]).reset_index()
        trending_df[Trending_Constants.COMMUNITY_WEIGHT] = (trending_df[Trending_Constants.Z_SCORE] - trending_df[Trending_Constants.Z_SCORE].min()) / (
                trending_df[Trending_Constants.Z_SCORE].max() - trending_df[Trending_Constants.Z_SCORE].min())
        trending_df[Trending_Constants.COMMUNITY_WEIGHT] = (trending_df[Trending_Constants.COMMUNITY_WEIGHT] - trending_df[Trending_Constants.COMMUNITY_WEIGHT].min()) / (
                trending_df[Trending_Constants.COMMUNITY_WEIGHT].max() - trending_df[Trending_Constants.COMMUNITY_WEIGHT].min())
        trending_df[Trending_Constants.SCORE] = trending_df.apply(lambda x: 0.5 * x[Trending_Constants.Z_SCORE] + 0.5 * x[Trending_Constants.COMMUNITY_WEIGHT], axis=1)
        trending_df[Trending_Constants.SCORE] = trending_df.apply(lambda x: 0.5 * x[Trending_Constants.Z_SCORE] + 0.5 * x[Trending_Constants.COMMUNITY_WEIGHT], axis=1)
        trending_df = trending_df.sort_values([Trending_Constants.SCORE], ascending=[False]).reset_index().drop(
            columns=[Trending_Constants.LEVEL, Trending_Constants.INDEX])
    else:
        trending_df = personal_trending.sort_values([Trending_Constants.Z_SCORE], ascending=[False]).reset_index()
    trending_df.rename(columns={Trending_Constants.FILE_ID: Trending_Constants.FILE_ID_SMALL},inplace=True)
    return trending_df[[Trending_Constants.FILE_ID_SMALL, Trending_Constants.CODE]].to_dict(orient=Trending_Constants.RECORDS)


def cross_ranking(trending_files, repeat_files):
    repeat_index = 0
    trending_index = 0
    final_results = []
    while repeat_index < len(repeat_files) or trending_index < len(trending_files):
        if repeat_index < len(repeat_files):
            final_results.append(repeat_files[repeat_index])
            repeat_index += 1
        if trending_index < len(trending_files):
            final_results.append(trending_files[trending_index])
            trending_index += 1
        if trending_index < len(trending_files):
            final_results.append(trending_files[trending_index])
            trending_index += 1
    return final_results


def remove_duplicates(list_of_dicts):
    unique_elements = []
    seen_file_ids = set()  # Use a set to track seen file_ids for efficiency
    for element in list_of_dicts:
        file_id = element.get("file_id")
        if file_id not in seen_file_ids:
            seen_file_ids.add(file_id)
            unique_elements.append(element)
    return unique_elements



def get_ranked_results(repeat_df, trending_df, community_trending_df, hour):
    if not repeat_df.empty or len(repeat_df) != 0:
        repeat_files = rank_repeat(repeat_df, hour)
    else:
        repeat_files = pd.DataFrame()
    if not trending_df.empty or len(community_trending_df) != 0:
        trending_files = rank_trending(trending_df, community_trending_df)
    else:
        trending_files = pd.DataFrame()
    list_of_files = cross_ranking(trending_files, repeat_files)
    return remove_duplicates(list_of_files)
