# A simplified version of the original code - https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition
import torch.nn as nn
import torch
import numpy as np

class dropout_layer(nn.Module):
    def __init__(self,device):
        super(dropout_layer, self).__init__()
        self.device = device
    def forward(self, input):
        # NOTE: this never checks self.training - it applies unconditionally
        # even under model.eval(), matching the original (already-shipped)
        # behavior. Left as-is; only the batch-independence below changed.
        #
        # Draw an independent mask PER BATCH ELEMENT (dim 0), constant across
        # the sequence dimension (dim 2) - same per-channel-dropout shape as
        # before, but no longer shared across images in a batch. Previously
        # the mask was drawn per-channel only and broadcast across dim 0,
        # which was invisible when every call was a single image (B=1) but
        # would have silently correlated the "randomness" across images
        # once batched inference was introduced.
        nums = (np.random.rand(input.shape[0], input.shape[1]) > 0.2).astype('float32')
        dummy_array_output = torch.from_numpy(nums).to(dtype=input.dtype, device=self.device)
        dummy_array_output_t = torch.reshape(
            dummy_array_output, (input.shape[0], input.shape[1], 1)
        )
        dummy_array_output_f = dummy_array_output_t.repeat(1, 1, input.shape[2])
        output =  input*dummy_array_output_f  #element-wise multiplication
        return output