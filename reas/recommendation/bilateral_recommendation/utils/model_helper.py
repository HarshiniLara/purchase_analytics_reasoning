import os
from collections import OrderedDict

import torch


def early_stopping(recall_list, stopping_steps):
    best_recall = max(recall_list)
    best_step = recall_list.index(best_recall)
    if len(recall_list) - best_step - 1 >= stopping_steps:
        should_stop = True
    else:
        should_stop = False
    return best_recall, should_stop


def save_model(model, model_dir=None, current_epoch=None, last_best_epoch=None, final_path=None):
    if model_dir:
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        model_state_file = os.path.join(model_dir, 'model_epoch{}.pth'.format(current_epoch))
        torch.save({'model_state_dict': model.state_dict(), 'epoch': current_epoch}, model_state_file)

    # global save
    if final_path:
        torch.save({'model_state_dict': model.state_dict(), 'epoch': current_epoch}, final_path)

    if last_best_epoch is not None and current_epoch != last_best_epoch:
        old_model_state_file = os.path.join(model_dir, 'model_epoch{}.pth'.format(last_best_epoch))
        if os.path.exists(old_model_state_file):
            os.system('rm {}'.format(old_model_state_file))


def load_model(model, model_path=None, checkpoint=None):
    if checkpoint is None:
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    print("Model Architecture :")
    for key in checkpoint['model_state_dict'].keys():
        print(key, checkpoint['model_state_dict'][key].shape)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def extend_tensor(original_tensor, extended_size):
    # Create extended tensor of zeros
    extended_tensor = torch.zeros(extended_size)

    # Get the original size and extended size
    original_size = original_tensor.size()

    # Determine the dimensions to copy from the original tensor
    copy_dims = tuple(slice(0, size) for size in original_size)

    # Copy values from the original tensor to the extended tensor
    extended_tensor[copy_dims] = original_tensor

    return extended_tensor


