import torch
from torch.utils.data import Dataset, DataLoader

class FastTensorDataset(Dataset):
    def __init__(self, *tensors):
        self.tensors = tensors

    def __len__(self):
        return self.tensors[0].size(0)

    def __getitem__(self, idx):
        return tuple(t[idx] for t in self.tensors)

class FastTensorDataLoader(DataLoader):
    def __init__(self, *tensors, batch_size=64, shuffle=True):
        dataset = FastTensorDataset(*tensors)
        super().__init__(dataset, batch_size=batch_size, shuffle=shuffle)
