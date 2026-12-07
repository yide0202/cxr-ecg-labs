"""Topic91: three learned source vectors; no additional modality tokens."""
from torch import nn

class ModalityEmbedding(nn.Embedding):
    def __init__(self,d):
        super().__init__(3,d); nn.init.normal_(self.weight,std=.02)
