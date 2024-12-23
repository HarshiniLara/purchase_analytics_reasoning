"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   16/05/24

"""
from abc import ABC, abstractmethod


class Abstract(ABC):

    """
    An abstract base class for data modeling.

    This class defines a common interface for data models, including training,
    retraining, and prediction methods.

    """

    @abstractmethod
    def pre_process(self, *args):
        """
        Train the data model with the provided data.

        This method should be implemented by concrete subclasses to train
        the data model using the given data.

        :param args: Input data required for training.
        :type args: Any
        """
        pass

    @abstractmethod
    def train(self, *args):
        """
        Train the data model with the provided data.

        This method should be implemented by concrete subclasses to train
        the data model using the given data.

        :param args: Input data required for training.
        :type args: Any
        """
        pass

    @abstractmethod
    def retrain(self, *args):
        """
        Retrain the data model with new data.

        This method should be implemented by concrete subclasses to retrain
        the data model using new data while preserving the existing knowledge.

        :param args: New data for retraining.
        :type args: Any
        """
        pass

    @abstractmethod
    def split(self,*args):
        pass

    @abstractmethod
    def get_best_model(self, *args):
        pass

    @abstractmethod
    def predict(self, *args):
        """
        Make predictions using the trained data model.

        This method should be implemented by concrete subclasses to make
        predictions based on the trained data model.

        :param args: Input data for making predictions.
        :type args: Any
        """
        pass