"""
 @Author  Deeps (11678)
 @email   deepan.mn@zohocorp.com
 @Date   29/10/23

"""

import inspect


def custom_saver(model, manual=True, inference_only=False):
    """
    Save the model components for later storage.

    Parameters
    ----------
    model : object
        The machine learning model to be saved.
    manual : bool, optional (default=True)
        Whether to save model variables manually using numpy.
    inference_only : bool, optional (default=False)
        Whether to save model variables only for inference.

    Returns
    -------
    model_info : dict
        A dictionary containing model information.

    Notes
    -----
    This function saves various components of a machine learning model, including hyperparameters, default recommendations,
    and TensorFlow variables. The saved components can be used for later model storage or deployment.

    - If `manual` is True, TensorFlow variables are saved.
    - If `inference_only` is True, only variables related to inference are saved.

    Example usage:
     model = MyMachineLearningModel()
     saved_info = custom_save_model(model, manual=True, inference_only=False)
    """
    model_info = {}

    def save_params(model, model_info):
        """
        Save the model's hyperparameters.

        Parameters
        ----------
        model : object
            The machine learning model.
        model_info : dict
            A dictionary to store the model information.
        """
        hparams = dict()
        arg_names = list(inspect.signature(model.__init__).parameters.keys())

        if "data_info" in arg_names:
            arg_names.remove("data_info")
        if "device" in arg_names:
            arg_names.remove("device")
        for p in arg_names:
            hparams[p] = model.all_args[p]
        print("The custom - hyper parameter is ", hparams)
        model_info["hyper_parameters"] = hparams

    def save_default_recs(model, model_info):
        """
        Save the model's default recommendations.

        Parameters
        ----------
        model : object
            The machine learning model.
        model_info : dict
            A dictionary to store the model information.
        """
        if model.default_recs is not None:
            model_info["default_recs"] = model.default_recs.tolist()

    def save_tf_variables(model, model_info, inference_only):
        """
        Save TensorFlow variables of the model.

        Parameters
        ----------
        model : object
            The machine learning model.
        model_info : dict
            A dictionary to store the model information.
        inference_only : bool
            Whether to save only inference-related variables.
        """
        variables = {}
        trainable_var = {}
        dummy_list = []
        for v in model.sess.graph.get_collection('variables'):
            dummy_list.append(v.name)
            print("The Loop for global variable customization", dummy_list)

            if inference_only:
                # Also save moving_mean and moving_var for batch_normalization
                if v in model.sess.graph.get_collection('variables') or "moving" in v.name:
                    variables[v.name] = model.sess.run(v)
            else:
                variables[v.name] = model.sess.run(v)
        model_info["tf_variables"] = variables
        for tv in model.sess.graph.get_collection('trainable_variables'):
            trainable_var[tv.name] = model.sess.run(tv)
        model_info["trainable_variables"] = trainable_var

    save_params(model, model_info)
    save_default_recs(model, model_info)

    if manual:
        save_tf_variables(model, model_info, inference_only)

    print("The model saving has been customized - Hyper_parameter", model_info["hyper_parameters"])
    print("The model saving has been customized - default_recs", model_info["default_recs"])

    return model_info
