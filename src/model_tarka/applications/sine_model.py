# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd

# create a dataset of sine values
class sindata(torch.utils.data.Dataset):

    def __init__(self, n):
        self.n = n
        self.epsilon = 1e-2
        self.xpoints = np.random.rand(n)
        self.ypoints = ( np.sin(self.xpoints*2*np.pi) + 
                         (np.random.rand(n)-0.5)*self.epsilon
        )
        return 

    def __len__(self):
        return self.n
    

    def __getitem__(self, idx):
        return (torch.tensor([self.xpoints[idx]], dtype=torch.float32),
                    torch.tensor([self.ypoints[idx]], dtype=torch.float32))
    

class sinmodel(nn.Module):

    def __init__(self, hidden_n):
        super().__init__()
        self.l1 = nn.Linear(1, hidden_n)
        self.l2 = nn.Linear(hidden_n, 1)

    def forward(self, x):
        x = self.l1(x)
        x = F.relu(x)
        x = self.l2(x)
        return x


sinLoss = torch.nn.MSELoss
#sinLoss = torch.nn.CrossEntropyLoss
