import time
import torch
import logging


start = None


def timeit(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed_time = time.time() - start_time
        print("Elapsed Time:", elapsed_time, "seconds")
        return result
    return wrapper


def timeit_strt():
    global start
    start = time.time()

def timeit_end():
    elapsed_time = time.time() - start
    print("Elapsed Time:", elapsed_time, "seconds")



def entity_mapping(entity_name, target_entity, mappings):
    '''
    {
        occupation : {
                education : [],
                industry : []
        },

    }
    '''
    if entity_name in mappings and target_entity in mappings[entity_name]:
        return random.choice(mappings[entity_name][target_entity])
    else:
        return None



# def random_normal_selection(entity_list):
#     n = len(entity_list)
#     random_number = np.random.normal()  # Generate random number from normal distribution
#     index = int(random_number * n)  # Map random number to list index
#     index = min(max(index, 0), n - 1)  # Ensure index is within range
#     selected_string = lst[index]  # Retrieve string at selected index
#     return selected_string


def Harmonic_Mean(a, b, epsilon=1e-6):
    reciprocal_a = torch.reciprocal(a.clone())
    reciprocal_b = torch.reciprocal(b.clone())

    # Handle zero elements by replacing them with epsilon
    reciprocal_a[a == 0] = epsilon
    reciprocal_b[b == 0] = epsilon

    # Compute harmonic mean element-wise
    harmonic_mean_ab = 2 / (reciprocal_a + reciprocal_b)

    return harmonic_mean_ab



def Cosine_Similarity(embeddings1, embeddings2):
    # Compute cosine similarity between two sets of embeddings
    dot_product = torch.matmul(embeddings1, embeddings2.t())
    norm1 = torch.norm(embeddings1, dim=1, keepdim=True)
    norm2 = torch.norm(embeddings2, dim=1, keepdim=True)
    similarity = dot_product / (norm1 * norm2.t())
    return similarity