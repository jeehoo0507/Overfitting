import torch
import torch.nn as nn
import torch.optim as optim 

torch.manual_seed(0)

x_train = torch.tensor([[1],[2],[3]], dtype=torch.float32)
y_train = torch.tensor([[2],[4],[6]], dtype=torch.float32)

model = nn.Sequential(
    nn.Linear(1, 1000),
    nn.ReLU(),
    nn.Linear(1000, 100),
    nn.ReLU(),
    nn.Linear(100, 1)
)

optimizer = optim.SGD(model.parameters(), lr=0.01) 

lambda_l2 = 0.001

nb_epochs = 100
for epoch in range(nb_epochs + 1):
    hypothesis = model(x_train)
    cost = torch.mean((hypothesis - y_train) ** 2)
    
  
    l2_reg = sum((param ** 2).sum() for param in model.parameters())
    
    total_loss = cost + lambda_l2 * l2_reg

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f'Epoch {epoch:4d}/{nb_epochs} Cost: {cost.item():.6f} L2: {l2_reg.item():.6f}')
        
print("Final cost:", cost.item())
print("w:", model[0].weight, "b:", model[0].bias)
print("예측 (after training)", model(torch.tensor([[4.0]])))