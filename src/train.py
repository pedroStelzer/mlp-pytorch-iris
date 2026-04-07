import torch
import torch.nn as nn


def train_model(model, train_loader, test_loader, config):
    criterion = nn.CrossEntropyLoss()

    if config["optimizer"] == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config["lr"],
            momentum=config["momentum"]
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["lr"]
        )

    train_losses = []
    test_losses = []

    for epoch in range(config["epochs"]):
        model.train()
        total_loss = 0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_losses.append(total_loss / len(train_loader))

        # avaliação
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                test_loss += loss.item()

        test_losses.append(test_loss / len(test_loader))

    return train_losses, test_losses


def evaluate_model(model, data_loader):
    correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            outputs = model(X_batch)
            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

    return correct / total