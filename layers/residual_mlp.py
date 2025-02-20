import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim=2):
        super(MLP, self).__init__()
        self.hidden_dims = [input_dim] + hidden_dims
        self.hidden_layers = nn.ModuleList()
        self.leaky_relu = nn.LeakyReLU(0.1)
        for i in range(len(self.hidden_dims) - 1):
            self.hidden_layers.append(nn.Linear(self.hidden_dims[i], self.hidden_dims[i + 1]))
        self.output_layer = nn.Linear(self.hidden_dims[-1], output_dim)

        ## Xavier initialization
        for name, param in self.named_parameters():
            if 'norm' not in name:
                if 'bias' in name:
                    nn.init.constant_(param, 0.0)
                elif 'weight' in name:
                    nn.init.xavier_normal_(param)

    def forward(self, x):
        for layer in self.hidden_layers:
            x = self.leaky_relu(layer(x))
        x = self.output_layer(x)
        return x