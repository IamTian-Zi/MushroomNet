"""Learn four images from a PyTorch Dataset and check the shared memory."""
import numpy as np
import torch
from torch.utils.data import TensorDataset
import mushroomnet as mn
from mushroomnet.torch import MushroomLayer

images = torch.eye(4, dtype=torch.float32).reshape(4, 1, 2, 2)
labels = torch.tensor([0, 1, 0, 1])
dataset = TensorDataset(images, labels)
memory = mn.MushroomBody(4, kc_dim=128, fan_in=2, top_k=8, output_dim=2,
                         learning_rule="count", seed=123)
mn.Trainer(memory).fit(dataset, batch_size=2)
head = MushroomLayer(memory)
scores = head(images.flatten(1))
np.testing.assert_array_equal(scores.numpy(), memory.predict_images(images.numpy()))
assert torch.equal(scores.argmax(dim=1), labels)
print(scores.argmax(dim=1).tolist())
