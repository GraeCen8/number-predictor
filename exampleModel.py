import torch
import torch.nn as nn


class NumberPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(6, 20)
        self.layer2 = nn.Linear(20, 40)
        self.layer3 = nn.Linear(40 , 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.relu(x)
        x = self.layer3(x)
        x = self.sigmoid(x)
        return x


network = NumberPredictor()
data = torch.tensor([[1.0,2.0,3.0,4.0,5.0,6.0], [1.2,5.6,10.1,4.6,1.2,2.1]])
output = torch.tensor([[0.5],[0.5]])
new_data = torch.tensor([[1.0,2.0,3.0,4.0,5.0,6.0], [1.2,5.6,10.1,4.6,1.2,2.1]])

# training loop 
lossfunction = nn.MSELoss()
optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
epochs = 60

for x in range(epochs):
        print(f"Epoch {x}")
        predictions = network(data)
        loss = lossfunction(predictions, output)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    

print(network(data))
print(network(new_data))
