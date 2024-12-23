

class DPKGNN_CONFIG:
    SEED = 2023

    KG_TRAIN_BATCH_SIZE = 512
    USERKG_TRAIN_BATCH_SIZE = KG_TRAIN_BATCH_SIZE * 2
    CF_TRAIN_BATCH_SIZE = 32
    PREF_TRAIN_BATCH_SIZE = 32
    KG_FINETUNE_BATCH_SIZE = 8
    USERKG_FINETUNE_BATCH_SIZE = KG_FINETUNE_BATCH_SIZE * 2
    CF_FINETUNE_BATCH_SIZE = 8
    TEST_BATCH_SIZE = 1000
    PRINT_EVERY = 1

    EMBED_DIM = 128
    RELATION_DIM = 128
    CONV_DIM_LIST = [128, 256, 128, 64]     # Dimensions of the network
    MESS_DROPOUT = [0.1, 0.1, 0.1, 0.1]
    LEARNING_RATE_KG = 0.001
    LEARNING_RATE_USERKG = 0.001
    LEARNING_RATE_PREF = 0.001
    LEARNING_RATE_CF = 0.001
    LEARNING_RATE_FINETUNING = 0.001
    N_EPOCH_KG = 50
    N_EPOCH_USERKG = 50
    N_EPOCH_CF = 25
    EARLY_STOPPING_STEPS = 20
    EVALUATE_EVERY = 10
    Ks = [10, 20, 40, 60, 80, 100]          # Top Ks to evaluate
    N_ITR_TO_MPASS = 2
    TRANSFER_LEARNING = 1
    KG_L2LOSS_LAMBDA = 1e-5
    CF_L2LOSS_LAMBDA = 1e-5
    NODE_INTERPOLATION_CONSTANT = 0.5



    LAPLACIAN_TYPE = "random-walk"          # type of the adjacency (laplacian) matrix from {symmetric, random-walk}
    AGG_TYPE = "gcn"                        # type of the aggregation layer from {gcn, graphsage, bi-interaction}
    LAYERS_TO_FREEZE = 2                    # No. of layers to freeze



