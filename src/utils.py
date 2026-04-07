import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_curves(train_losses, test_losses):
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.legend()
    plt.title("Loss Curve")
    plt.show()


def plot_decision_boundary(model, X, y):
    
    X = X.numpy()
    y = y.numpy()

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))

    mean_feat2 = X[:, 2].mean()
    mean_feat3 = X[:, 3].mean()

    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_full = np.zeros((grid.shape[0], 4))
    grid_full[:, 0] = grid[:, 0]
    grid_full[:, 1] = grid[:, 1]
    grid_full[:, 2] = mean_feat2 # Valor médio
    grid_full[:, 3] = mean_feat3 # Valor médio
    grid_tensor = torch.tensor(grid_full, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        preds = model(grid_tensor)
        preds = torch.argmax(preds, dim=1).numpy()

    preds = preds.reshape(xx.shape)

    plt.contourf(xx, yy, preds, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y)
    plt.title("Decision Boundary")
    plt.show()