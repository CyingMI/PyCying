import torch
import torch.nn as nn
from .operator_layer import OperatorLayer2d

class BaseOperatorModel(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = params
        self.num_layers = len(params)
        self.batch_norm = self._create_batch_norm()
        self.opt_layers = self._create_opt_layers()

    def _create_batch_norm(self):
        raise NotImplementedError
    
    def _create_opt_layers(self):
        raise NotImplementedError

    def forward(self, input):
        history = input[None,...]
        for i, layer in enumerate(self.opt_layers):
            output = self.batch_norm[i](layer(history))[None,...]
            history = torch.cat([history, output], dim=0)
        return history[-1]


class OperatorModel2d(BaseOperatorModel):
    def __init__(self, params):
        super().__init__(params)

    def _create_batch_norm(self):
        return nn.ModuleList([
            nn.BatchNorm2d(param['out_channels']) for param in self.params
        ])

    def _create_opt_layers(self):
        return nn.ModuleList(
            [OperatorLayer2d(**param) for param in self.params]
        )