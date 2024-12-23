"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   29/10/23

"""
import tensorflow as tf
from libreco.algorithms import *


def custom_loader(model_type, model_info, data_info):
    """Load a saved TF model and return it for prediction.

    Parameters
    ----------
    model_type : type of algorithms
    model_info : dict
        A dictionary containing model information, including 'tf_variables', 'hyper_parameters', and 'default_recs'.
    data_info : :class:`~libreco.data.DataInfo` object
        Object that contains some useful information.

    Returns
    -------
    model : instance of Model
        Loaded and initialized TF model for prediction.
    """
    variables = model_info["tf_variables"]
    trainable_var = model_info["trainable_variables"]
    print("The variables are", data_info)
    hparams = model_info['hyper_parameters']
    hparams['data_info'] = data_info

    model = globals()[model_type](**hparams)
    model.build_model()

    model.default_recs = model_info["default_recs"]

    # Initialize TensorFlow variables
    model.sess.run(tf.compat.v1.global_variables_initializer())

    for v in variables:
        if v in trainable_var or "moving" == v:
            model.sess.run(v)

    return model
