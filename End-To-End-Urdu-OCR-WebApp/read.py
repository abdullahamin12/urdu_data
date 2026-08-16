# A simplified version of the original code - https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition
import math
import torch
from PIL import Image
import torch.utils.data
from utils import NormalizePAD

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

def _preprocess_crop(img_cropped, transform):
    """ Shared image processing for both single and batched recognition. """
    img = img_cropped.convert('L')
    img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    w, h = img.size
    ratio = w / float(h)
    if math.ceil(32 * ratio) > 400:
        resized_w = 400
    else:
        resized_w = math.ceil(32 * ratio)
    img = img.resize((resized_w, 32), Image.Resampling.BICUBIC)
    return transform(img)  # (1, 32, 400) - fixed size regardless of input width


def text_recognizer(img_cropped, model, converter, device):
    """ Image processing """
    transform = NormalizePAD((1, 32, 400))
    img = _preprocess_crop(img_cropped, transform)
    img = img.unsqueeze(0)
    batch_size = 1
    img = img.to(device)
    if next(model.parameters()).is_cuda and next(model.parameters()).dtype == torch.float16:
        img = img.half()

    """ Prediction """
    preds = model(img)
    preds_size = torch.IntTensor([preds.size(1)] * batch_size)
    _, preds_index = preds.max(2)
    preds_str = converter.decode(preds_index.data, preds_size.data)[0]
    return preds_str


def text_recognizer_batch(img_crops, model, converter, device):
    """
    Batched version of text_recognizer(): runs N crops through the
    recognition model in one forward pass instead of N sequential calls.

    Safe to batch because every crop is already resized/padded to the
    SAME fixed (1, 32, 400) canvas before any batching decision is made
    (see NormalizePAD above) - no variable-length padding logic needed.

    Returns a list of decoded strings, same order as img_crops.
    """
    if not img_crops:
        return []
    transform = NormalizePAD((1, 32, 400))
    tensors = [_preprocess_crop(im, transform) for im in img_crops]
    batch = torch.stack(tensors).to(device)  # (B, 1, 32, 400)
    if next(model.parameters()).is_cuda and next(model.parameters()).dtype == torch.float16:
        batch = batch.half()
    batch_size = batch.size(0)

    preds = model(batch)
    preds_size = torch.IntTensor([preds.size(1)] * batch_size)
    _, preds_index = preds.max(2)
    preds_strs = converter.decode(preds_index.data, preds_size.data)
    return preds_strs

# if __name__ == '__main__':
#     image_path = "test.jpg"
#     img_cropped = Image.open(image_path)
#     preds_str = text_recognizer(img_cropped)
#     print(preds_str)