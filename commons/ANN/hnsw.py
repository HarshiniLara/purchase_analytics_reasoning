import json
import traceback

import hnswlib
import logging as log

import numpy
import numpy as np
from pandas.api.types import is_numeric_dtype
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from typing import Dict, List, Union
import time, os, copy

#from resources.handlers.zos.zosmanager import ZosManager

log.basicConfig(
    format="%(asctime)s,%(msecs)d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
    datefmt="%Y-%m-%d:%H:%M:%S",
    level=log.DEBUG
)

DataFrame = pd.DataFrame
Series = pd.Series
HNSW_Model = hnswlib.Index
Neighbour_Ids = List[int]
Neighbours = List[List[float]]
Distances = List[List[float]]
Model_Meta = Dict[str, object]
Float_or_Int = Union[float, int]


def calculate_time(func):
    def inner(*args, **kwargs):
        begin = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        time_taken = round(end - begin, 9)
        log.info(f"Total time taken by {func.__name__} function : {time_taken} seconds")
        return result

    return inner


class HNSW:
    def __init__(self):
        self.model: HNSW_Model = None
        self.model_meta: dict = dict()

    def get_model_meta(self) -> Model_Meta:
        return self.model_meta

    def get_model(self) -> HNSW_Model:
        return self.model

    def fit_model(self,
                  df: DataFrame,
                  max_points: int,
                  efc: int,
                  m: int,
                  nt: int,
                  distance_metric: str = 'l2') -> HNSW_Model:

        log.info(f"hnsw.py : HNSW.fit_model() : HNSW model training INITIATED . ")

        log.info(f"hnsw.py : HNSW.fit_model() : Given DataFrame shape for training - {df.shape} .")

        n_fields = df.shape[1]
        model = hnswlib.Index(space=distance_metric, dim=n_fields)
        model.init_index(max_elements=max_points, ef_construction=efc, M=m)
        model.add_items(df, num_threads=nt)
        model.set_ef(efc)

        current_df_size = df.shape[0]

        log.info(
            f"hnsw.py : HNSW.fit_model() : HNSW model with max limit ({max_points}) training completed SUCCESSFULLY for {current_df_size} data points .")

        return model

    def kneighbours(self,
                    df: DataFrame,
                    k: int) -> (Neighbours, Distances):
        bigin_time = time.time()
        log.info(f"hnsw.py : HNSW.kneighbours() : INITIATING the search for k Nearest Neighbours .")

        neighbours, distances = None, None
        try:
            model = self.model
            model_meta = self.model_meta

            if model is None:
                log.info(f'hnsw.py :  HNSW.kneighbours() : Model was not fitted to a dataset previously.')
                raise Exception('Model was not fitted to a dataset previously .')

            elif len(model_meta) == 0:
                log.info(f'hnsw.py :  HNSW.kneighbours() : Model Meta was empty .')
                raise Exception('Model Meta was empty .')

            k_dtype = type(k)
            k_is_int = k_dtype is int
            if not k_is_int:
                log.info(
                    f"hnsw.py :  HNSW.get_kneighbours() : k({k}) should be in int data type, but given data type is ({k_dtype}) .")
                raise Exception(
                    f"hnsw.py :  HNSW.get_kneighbours() : k({k}) should be in int data type, but given data type is ({k_dtype}) .")


            current_model_elements_count = model_meta['current_elements_count']
            if not (0 < k <= current_model_elements_count):
                log.info(
                    f"hnsw.py :  HNSW.get_kneighbours() : k({k}) should be greater than 0 and less than current model elements count({current_model_elements_count}) .")
                raise Exception(
                    f"k({k}) should be greater than 0 and less than current model elements count({current_model_elements_count}) .")

            df_unique_field_name = model_meta['df_unique_field_name']
            df, df_unique_column = self.validate_df(df, unique_field_name=df_unique_field_name)

            model_data_cols = self.model_meta['df_columns']
            df_cols = df.columns

            query_data_cols_count = len(df_cols)
            model_data_cols_count = len(model_data_cols)

            if query_data_cols_count != model_data_cols_count:
                log.info(
                    f"hnsw.py :  HNSW.kneighbours() : Querying df columns count excluding unique id ({query_data_cols_count}) and model trained df columns count ({model_data_cols_count}) were doesn't match ({query_data_cols_count} != {model_data_cols_count}).")
                raise Exception(
                    f"Querying df columns count excluding unique id({query_data_cols_count}) and model trained df columns count({model_data_cols_count}) were doesn't match ({query_data_cols_count} != {model_data_cols_count}).")

            neighbours, distances = self.get_kneighbours(df=df, k=k, model=model, model_meta=model_meta)

        except Exception as exp:
            log.error(
                f"hnsw.py :  HNSW.kneighbours() :EXCEPTION occurred while searching nearest neighbours ...{exp}")
            neighbours, distances = None, None

        finally:
            end_time = time.time()
            time_gap = round(end_time - bigin_time, 9)
            log.info(
                f"hnsw.py :  HNSW.get_kneighbours() : Total time taken for finding nearest neighbors is {time_gap} seconds .")
            return neighbours, distances

    def get_kneighbours(self,
                        df: DataFrame,
                        k: int,
                        model: HNSW_Model,
                        model_meta: dict,
                        for_additional_data: bool = False) -> (Neighbours, Distances):

        neighbours, distances = None, None

        log.info(
            f"hnsw.py : HNSW.get_kneighbours() : Shape of given DataFrame for finding {k} Nearest Neighbours - {df.shape} .")


        neighbour_ids, distances = model.knn_query(data=df, k=k)

        if for_additional_data:
            neighbour_ids = (model_meta['current_elements_count'] - 1) - neighbour_ids
        neighbours = []
        df_unique_column = model_meta['df_unique_column']
        df_unique_column = pd.Series(df_unique_column)
        for knn_ids in neighbour_ids:
            neighbours.append(df_unique_column.iloc[knn_ids].tolist())

        log.info(f"hnsw.py : HNSW.get_kneighbours() : {k} Nearest Neighbours for given data found SUCCESSFULLY.")

        return neighbours, distances

    def extract_model_meta(self, model: HNSW_Model,
                           df: DataFrame,
                           df_unique_field_name: str,
                           df_unique_column: pd.Series) -> dict:
        log.info(f"hnsw.py : HNSW.extract_model_meta() : Model meta extraction INITIATED .")
        model_meta = dict()

        model_meta['df_columns'] = df.columns.tolist()
        model_meta['df_field_dtypes'] = dict(df.dtypes)
        model_meta['dimension'] = model.dim
        model_meta['ef_construction'] = model.ef_construction
        model_meta['ef'] = model.ef
        model_meta['max_elements'] = model.get_max_elements()
        model_meta['current_elements_count'] = model.get_current_count()
        model_meta['distance_metric'] = model.space
        model_meta['m'] = model.M
        model_meta['threads_count'] = model.num_threads
        model_meta['df_unique_field_name'] = df_unique_field_name
        model_meta['df_unique_field_dtype'] = df_unique_column.dtype
        model_meta['df_unique_column'] = df_unique_column.tolist()

        # avg_accuracy, min_accuracy, max_accuracy = self.evaluate_model(df=df, model=model, model_meta=model_meta)

        # model_meta['avg_accuracy'] = avg_accuracy
        # model_meta['min_accuracy'] = min_accuracy
        # model_meta['max_accuracy'] = max_accuracy

        log.info(f"hnsw.py : HNSW.extract_model_meta() : Model meta extraction FINISHED .")

        return model_meta

    def update_model_meta(self, model_meta: dict, model: HNSW_Model, new_df_unique_column: pd.Series) -> dict:
        log.info(f"hnsw.py : HNSW.update_model_meta() : Model meta updation INITIATED .")
        if model is not None:

            model_meta['current_elements_count'] = model.get_current_count()

            previous_df_unique_column = model_meta['df_unique_column']
            previous_df_unique_column = pd.Series(previous_df_unique_column)

            complete_df_unique_column = pd.concat([previous_df_unique_column, new_df_unique_column])

            df = pd.DataFrame(model.get_items(model.get_ids_list()))
            df.reset_index(drop=True, inplace=True)

            model_meta['df_unique_column'] = complete_df_unique_column.tolist()

            # avg_accuracy, min_accuracy, max_accuracy = self.evaluate_model(df=df, model=model, model_meta=model_meta, for_additional_data=True)

            # model_meta['avg_accuracy'] = avg_accuracy
            # model_meta['min_accuracy'] = min_accuracy
            # model_meta['max_accuracy'] = max_accuracy
        else:
            log.info(f'hnsw.py :  HNSW.update_model_meta() : Given modelmeta for updation is None')

        log.info(f"hnsw.py : HNSW.update_model_meta() : Model meta updation FINISHED .")

        return model_meta

    def validate_df(self, df: DataFrame, unique_field_name: str) -> (DataFrame, Series):
        log.info(f'hnsw.py :  HNSW.validate_df() : DataFrame validation INITIATED .')

        df_type = type(df)
        if df is None:
            log.info(f'hnsw.py :  HNSW.validate_df() : DataFrame object was None.')
            raise Exception('DataFrame object was None.')

        if df_type is not pd.DataFrame:
            log.info(
                f"hnsw.py :  HNSW.validate_df() : Expected 'pandas.core.frame.DataFrame' type object for parameter 'df', but given object is of type '{df_type}'.")
            raise Exception(
                f"Expected 'pandas.core.frame.DataFrame' type object for parameter 'df', but given object is of type '{df_type}'.")

        if len(df) == 0:
            log.info(f'hnsw.py : HNSW.validate_df() : DataFrame has no data.')
            raise Exception("DataFrame has no data.")

        if df.isnull().values.any():
            log.info(f'hnsw.py : HNSW.validate_df() : DataFrame has null values.')
            raise Exception('DataFrame has null values.')

        df_cols_has_unique_field = unique_field_name in df.columns
        if not df_cols_has_unique_field:
            raise Exception(
                f'Given unique field ({unique_field_name}) is not present in df columns - {df.columns.tolist()} .')

        given_df_shape = df.shape
        df, df_unique_column = df.drop(unique_field_name, axis=1), df[unique_field_name]
        df.reset_index(drop=True, inplace=True)
        df_unique_column.reset_index(drop=True, inplace=True)

        df = df.convert_dtypes()
        d_types = df.dtypes
        is_all_numeric = all(d_types.apply(is_numeric_dtype))
        if not is_all_numeric:
            raise Exception(
                f'In given df all fields except unique field ({unique_field_name}) should be numric dtypes : {d_types.to_dict()} .')

        log.info(f'hnsw.py :  HNSW.validate_df() : DataFrame validation COMPLETED .')


        return df, df_unique_column

    def fit(self,
            df: DataFrame,
            max_limit: int,
            unique_field_name: str,
            distance_metric: str = 'cosine') -> bool:
        model, model_meta = None, None
        bigin_time = time.time()
        training_status = False
        try:
            df, df_unique_column = self.validate_df(df=df, unique_field_name=unique_field_name)
            df_datapoints_count = df.shape[0]
            if df_datapoints_count > max_limit:
                log.info(f"hnsw.py :  HNSW.fit() : Given df's records count ({df_datapoints_count}) is greater than max data limit ({max_limit}) .")
                raise Exception(f"Given df's records count ({df_datapoints_count}) is greater than max data limit ({max_limit}) .")
            efc = 250
            m = 80
            nthreads = 32

            model: HNSW_Model = self.fit_model(df=df,
                                               max_points=max_limit,
                                               efc=efc,
                                               m=m,
                                               nt=nthreads,
                                               distance_metric=distance_metric)
            df_records_count = df.shape[0]

            if model is None:
                raise Exception('Model not trained, model object is None .')
            elif model.get_current_count() != df_records_count:
                raise Exception('Model not trained for all given data .')

            model_meta = self.extract_model_meta(model=model,
                                                 df=df,
                                                 df_unique_field_name=unique_field_name,
                                                 df_unique_column=df_unique_column)
            if len(model_meta) == 0:
                raise Exception('Model Meta was empty.')
            else:
                training_status = True

        except Exception as exp:
            log.error(f"hnsw.py : HNSW.fit() : EXCEPTION occurred while fitting df to model ...{exp} .")
            self.model = None
            self.model_meta = dict()
            training_status = False

        finally:
            self.model = model
            self.model_meta = model_meta

            end_time = time.time()
            time_gap = round(end_time - bigin_time, 9)
            log.info(
                f"hnsw.py :  HNSW.fit() : Total time taken for training and evaluating the model is {time_gap} seconds .")

            return training_status

    def evaluate_model(self, df: DataFrame, model: HNSW_Model, model_meta: dict, for_additional_data: bool = False) -> (float, float, float):
        log.info(f"hnsw.py : HNSW.evaluate_model() : HNSW Model evaluation INITIATED.")

        n_rows = len(df)
        k, n_points = self.get_k_and_n_points(n_rows)

        random_points = df.sample(n_points)
        hnsw_neighbours, _ = self.get_kneighbours(df=random_points, k=k, model=model, model_meta=model_meta, for_additional_data=for_additional_data)


        kNN = NearestNeighbors(algorithm='brute', metric='cosine')
        kNN.fit(df)
        distances, kNN_neighbour_ids = kNN.kneighbors(X=random_points, n_neighbors=k, return_distance=True)

        kNN_neighbours = []
        df_unique_column = model_meta['df_unique_column']
        df_unique_column = pd.Series(df_unique_column)
        for knn_ids in kNN_neighbour_ids:
            kNN_neighbours.append(df_unique_column.iloc[knn_ids].tolist())


        avg_accuracy, min_accuracy, max_accuracy = self.get_accuracies(kNN_neighbour_ids=kNN_neighbours,
                                                                       hnsw_neighbour_ids=hnsw_neighbours,
                                                                       n_points=n_points,
                                                                       k=k)

        log.info(
            f"hnsw.py : HNSW.evaluate_model() : Model's avg accuracy - {avg_accuracy}, min accuracy - {min_accuracy}, max accuracy - {max_accuracy}, evaluated with {k} nearest neighbours for {n_points} random records in df.")
        log.info(f"hnsw.py : HNSW.evaluate_model() : HNSW Model evaluation FINISHED.")
        
        return avg_accuracy, min_accuracy, max_accuracy

    def get_accuracies(self,
                       kNN_neighbour_ids: List[List[Float_or_Int]],
                       hnsw_neighbour_ids: List[List[Float_or_Int]],
                       n_points: int,
                       k: int) -> (float, float, float):

        log.info(f"hnsw.py : HNSW.get_accuracies() : Calculating Model accuracy INITIATED")
        accuracies = []
        min_accuracy = float('inf')
        max_accuracy = float('-inf')
        for i in range(n_points):
            hnsw_neighbour_indices = hnsw_neighbour_ids[i]
            kNN_neighbour_indices = kNN_neighbour_ids[i]
            match_count = 0
            for j in range(k):
                hnsw_index = hnsw_neighbour_indices[j]
                kNN_index = kNN_neighbour_indices[j]
                if hnsw_index == kNN_index:
                    match_count += 1

            acc = match_count / k
            accuracies.append(acc)
            min_accuracy = min(acc, min_accuracy)
            max_accuracy = max(acc, max_accuracy)

        avg_accuracy = round(sum(accuracies) / n_points, 4)
        log.info(f"hnsw.py : HNSW.get_accuracies() : Calculating Model accuracy FINISHED")

        return avg_accuracy, min_accuracy, max_accuracy

    def get_k_and_n_points(self, n_rows: int) -> (int, int):
        k = 1
        n_points = 1

        if 100 < n_rows:
            k = 100
            n_points = 100
        elif 50 < n_rows <= 100:
            k = 50
            n_points = 50
        elif 20 < n_rows <= 50:
            k = 20
            n_points = 20
        elif 5 < n_rows <= 20:
            k = 5
            n_points = 5

        return k, n_points

    def add_data(self, df: DataFrame) -> bool:
        log.info(f"hnsw.py : HNSW.add_data() : Adding new data to model INITIATED")

        is_data_added: bool = False
        old_model = copy.deepcopy(self.model)
        try:
            if self.model is None:
                log.info(f'hnsw.py : HNSW.add_data() : Model was not fitted to a dataset previously.')
                raise Exception('Model was not fitted to a dataset previously.')

            if len(self.model_meta) == 0:
                log.info(f'hnsw.py : HNSW.add_data() : Model meta is empty.')
                raise Exception('Model meta is empty.')

            unique_field_name = self.model_meta['df_unique_field_name']

            df, df_unique_column = self.validate_df(df=df, unique_field_name=unique_field_name)

            df_cols = df.columns
            model_data_cols = self.model_meta['df_columns']

            new_data_cols_count = len(df_cols)
            model_data_cols_count = len(model_data_cols)

            if not (new_data_cols_count == model_data_cols_count):
                log.info(
                    f"hnsw.py : HNSW.add_data() : Given df's columns count excluding unique id ({new_data_cols_count}) is not equal to model's dimension ({model_data_cols_count}) .")
                raise Exception("Given df's columns count excluding unique id is not equal to model's dimension .")

            model_max_points_limit = self.model_meta['max_elements']
            model_current_points_count = self.model_meta['current_elements_count']
            new_datapoints_count = df.shape[0]
            estimated_total_points_count = model_current_points_count + new_datapoints_count

            if estimated_total_points_count <= model_max_points_limit:
                log.info(
                    f"hnsw.py : HNSW.add_data() : Sum of new data count ({new_datapoints_count}) and previous data count ({model_current_points_count}) doesn't exceed model's max data limit ({model_max_points_limit}) : {estimated_total_points_count} <= {model_max_points_limit} .")
                
                threads_count = self.model_meta['threads_count']

                self.model.add_items(data=df, num_threads=threads_count)
                updated_model_meta = self.update_model_meta(model_meta=self.model_meta,
                                                            model=self.model,
                                                            new_df_unique_column=df_unique_column)
                self.model_meta = updated_model_meta
                is_data_added = True
            else:
                log.info(
                    f"hnsw.py : HNSW.add_data() : Sum of new data count ({new_datapoints_count}) and previous data count ({model_current_points_count}) is greater than model's max data limit ({model_max_points_limit}) : {estimated_total_points_count} > {model_max_points_limit} .")
                log.info(
                    f"hnsw.py : HNSW.add_data() : Model will be retrained with latest {model_max_points_limit} data.")
                
                train_df = df.tail(model_max_points_limit)
                train_df_unique_column = df_unique_column
                train_df_columns = self.model_meta['df_columns']
                train_df_size = train_df.shape[0]
                if train_df_size < model_max_points_limit:
                    req_prev_pts_cnt = model_max_points_limit - train_df_size

                    prev_df_unique_column = self.model_meta['df_unique_column']
                    prev_df_unique_column = pd.Series(prev_df_unique_column)
                    prev_df = pd.DataFrame(data=self.model.get_items(self.model.get_ids_list()), columns=train_df_columns)
                    prev_df[unique_field_name] = prev_df_unique_column

                    req_prev_df = prev_df.tail(req_prev_pts_cnt)

                    train_df[unique_field_name] = train_df_unique_column
                    train_df = req_prev_df.append(train_df)

                    train_df.reset_index(drop=True, inplace=True)

                max_elements = self.model_meta['max_elements']
                distance_metric = self.model_meta['distance_metric']
                self.fit(df=train_df,
                         max_limit=max_elements,
                         unique_field_name=unique_field_name,
                         distance_metric=distance_metric)
                if self.model:
                    is_data_added = True
            current_elements_count = self.model_meta['current_elements_count']
            log.info(f"hnsw.py : HNSW.add_data() : Total data points trained with model is - {current_elements_count} .")

        except Exception as exp:
            log.error(f"hnsw.py : HNSW.add_data() : EXCEPTION occurred while adding new data to model ...{exp}")

            self.model = old_model
            is_data_added = False
        finally:
            log.info(f"hnsw.py : HNSW.add_data() : Adding new data to model FINISHED")
            return is_data_added

    def store_model(self, save_location: str) -> None:
        if self.model is not None:
            self.model.save_index(save_location)
        else:
            print('Model was not initialized')


'''

@calculate_time
def putInZOS(model):
    status = ZosManager.put_object('common-bucket', 'hnsw-model', model)
    log.info(f'PUT status - {status}')


@calculate_time
def getFromZos():
    model = ZosManager.get_object('common-bucket', 'hnsw-model')
    return model
'''



