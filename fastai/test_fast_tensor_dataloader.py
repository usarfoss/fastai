import torch
from fastai.data.fast_tensor_dataloader import FastTensorDataLoader

def test_fast_tensor_data_loader():
    X = torch.randn(100, 5)
    y = torch.randint(0, 2, (100,))
    dl = FastTensorDataLoader(X, y, batch_size=10)
    for xb, yb in dl:
        assert xb.shape[0] <= 10
        assert yb.shape[0] <= 10
