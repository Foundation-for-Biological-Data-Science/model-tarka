# SPDX-FileCopyrightText: 2026 Foundation for Biological Data Science <asif@biologicaldatascience.org>
# SPDX-License-Identifier: MIT

import torch
import numpy as np

# create a dataset of sine values
class SineData(torch.utils.data.Dataset):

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
    
