import logging, json
from ast import literal_eval

import pandas as pd

from resources.handlers.data.DatasetProvider import DatasetProvider
from resources.rabbitmq.consumer_handler import RabbitMQConsumerHandler
from ..core.nmm_controller import Network_Matchmaking_Controller as Controller

class Bulk_Training_Consumer(RabbitMQConsumerHandler):

    def consume(self, message):
        message = json.loads(message)
        zg_id = message['zg_id']
        event_id = message.get('event_id', None)

        logging.info(f"Bulk_Training_Consumer consumed a message : {message}")

        if message['type'] == 'retrain':
            Controller(zg_id).train_model(retraining=True, event_id=event_id)
        else:
            attendee_profiles_path = message["attendee_profiles_path"]
            interactions_path = message["interactions_path"]
            attendee_id_column = message["attendee_id_column"]
            sender_column = message["sender_column"]
            receiver_column = message["receiver_column"]

            # get data from hdfs
            dsp = DatasetProvider()
            attendee_profiles = dsp.get_pandas_df(attendee_profiles_path)
            interactions = dsp.get_pandas_df(interactions_path)
            # attendee_profiles.to_csv("./attendee_profiles.csv")
            # interactions.to_csv("./interactions.csv")

            # get data from csv
            # attendee_profiles = pd.read_csv(attendee_profiles_path)
            # interactions = pd.read_csv(interactions_path)

            if not attendee_profiles.empty:
                attendee_profiles.rename(columns={attendee_id_column: 'id'}, inplace=True)
            if not interactions.empty:
                interactions.rename(columns={sender_column: 'sender_id', receiver_column: 'receiver_id'}, inplace=True)
                try:
                    interactions['receiver_id'] = interactions['receiver_id'].apply(literal_eval)
                except:
                    pass
                interactions = interactions.explode('receiver_id')
                interactions = interactions.to_dict(orient='records')

            Controller(zg_id).bulk_training(attendee_profiles, interactions, event_id)
