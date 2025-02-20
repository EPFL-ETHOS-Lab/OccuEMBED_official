import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class PositiveLinear(nn.Module):
    def __init__(self, init_const, add_bias=False):
        super(PositiveLinear, self).__init__()
        self.init_const = init_const
        self.add_bias = add_bias
        self.log_weight = nn.Parameter(torch.Tensor(1))
        if self.add_bias:
            self.bias = nn.Parameter(torch.Tensor(1))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.log_weight, self.init_const)
        if self.add_bias:
            nn.init.zeros_(self.bias)

    def forward(self, load_vector, sigma_vector):
        capacity = torch.relu(self.log_weight)  # Ensure positive capacity
        occu_mu_vector = capacity * load_vector
        occu_sigma_vector = capacity * sigma_vector
        if self.add_bias:
            occu_mu_vector += self.bias
        return occu_mu_vector, occu_sigma_vector

