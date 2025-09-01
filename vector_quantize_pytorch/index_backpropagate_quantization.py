import torch
import torch.nn as nn
from collections import namedtuple
from .IBQ import IndexPropagationQuantize
from vector_quantize_pytorch import LFQ

Return = namedtuple('Return', ['quantized', 'indices', 'entropy_aux_loss'])

class IBQ(nn.Module):
    def __init__(self, 
                dim=None,
                codebook_size=None,
                entropy_loss_weight=0.1,
                beta=0.25, 
                use_entropy_loss=True,
                remap=None, 
                unknown_index="random", 
                cosine_similarity=False,
                entropy_temperature=0.01,
                sample_minimization_weight=1.0, 
                batch_maximization_weight=1.0
        ):
        super(IBQ, self).__init__()
        embedding_dim = dim
        self.entropy_loss_weight = entropy_loss_weight
        self.quantize = IndexPropagationQuantize(codebook_size, embedding_dim, beta, use_entropy_loss,
                                                remap, unknown_index, cosine_similarity,
                                                entropy_temperature, sample_minimization_weight, batch_maximization_weight)
    
    def forward(self, x, **kwargs):
        z_q, diff, (_, _, indices) = self.quantize(x)
        
        if self.quantize.use_entropy_loss:
            quant_loss, sample_entropy, avg_entropy, entropy_loss = diff
            aux_loss = entropy_loss * self.entropy_loss_weight + quant_loss
        else:
            aux_loss = diff
        
        return Return(z_q, indices, aux_loss)