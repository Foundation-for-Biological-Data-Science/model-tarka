# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .config import SineModelConfig
    

class SineModel(nn.Module):

    def __init__(self, config: SineModelConfig):
        super().__init__()
        hidden_n = config.hidden_units
        self.l1 = nn.Linear(1, hidden_n)
        self.l2 = nn.Linear(hidden_n, 1)

    def forward(self, x):
        x = self.l1(x)
        x = F.relu(x)
        x = self.l2(x)
        return x


sineLoss = torch.nn.MSELoss
#sineLoss = torch.nn.CrossEntropyLoss
