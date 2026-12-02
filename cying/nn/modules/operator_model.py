import torch.nn as nn
from .operator_layer import OperatorLayer1d, OperatorLayer2d, OperatorLayer3d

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
        history = [input]
        for i, layer in enumerate(self.opt_layers):
            history[-1] = self.batch_norm[i](history[-1])
            history.append(layer(history))
        return history[-1]


class OperatorModel1d(BaseOperatorModel):
    def __init__(self, params):
        super().__init__(params)

    def _create_batch_norm(self):
        return nn.ModuleList([
            nn.BatchNorm1d(param['in_channels']) for param in self.params
        ])
    
    def _create_opt_layers(self):
        return nn.ModuleList([
            OperatorLayer1d(**param) for param in self.params
        ])


class OperatorModel2d(BaseOperatorModel):
    def __init__(self, params):
        super().__init__(params)

    def _create_batch_norm(self):
        return nn.ModuleList([
            nn.BatchNorm2d(param['in_channels']) for param in self.params
        ])

    def _create_opt_layers(self):
        return nn.ModuleList(
            [OperatorLayer2d(**param) for param in self.params]
        )


class OperatorModel3d(BaseOperatorModel):
    def __init__(self, params):
        super().__init__(params)

    def _create_batch_norm(self):
        return nn.ModuleList([
            nn.BatchNorm3d(param['in_channels']) for param in self.params
        ])
    
    def _create_opt_layers(self):
        return nn.ModuleList(
            [OperatorLayer3d(**param) for param in self.params]
        )