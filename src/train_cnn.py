import torch
import torch.nn as nn

from .models import FashionCNN


def train_and_validate(model, train_loader, test_loader, optimizer, criterion, device, epochs=10):
    train_acc_history = []
    test_acc_history = []

    for epoch in range(epochs):
        model.train()
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_acc = 100 * correct / total
        train_acc_history.append(train_acc)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        test_acc = 100 * correct / total
        test_acc_history.append(test_acc)

        print(
            f"Epoch [{epoch + 1}/{epochs}] - Train Acc: {train_acc:.2f}%, "
            f"Test Acc: {test_acc:.2f}%"
        )

    return train_acc_history, test_acc_history


def run_lr_sweep(
    learning_rates, train_loader, test_loader, device, epochs=10, use_batchnorm=True
):
    all_results = {}
    criterion = nn.CrossEntropyLoss()

    for lr in learning_rates:
        print(f"\n--- Testing Learning Rate: {lr} ---")
        model = FashionCNN(use_batchnorm=use_batchnorm).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        _, test_history = train_and_validate(
            model, train_loader, test_loader, optimizer, criterion, device, epochs=epochs
        )
        all_results[lr] = test_history

    return all_results


def train_batchnorm_comparison(best_lr, train_loader, test_loader, device, epochs=10):
    criterion = nn.CrossEntropyLoss()

    print("Starting Training: Model WITH BatchNorm...")
    model_with_bn = FashionCNN(use_batchnorm=True).to(device)
    optimizer_with_bn = torch.optim.Adam(model_with_bn.parameters(), lr=best_lr)
    _, hist_with_bn = train_and_validate(
        model_with_bn,
        train_loader,
        test_loader,
        optimizer_with_bn,
        criterion,
        device,
        epochs=epochs,
    )

    print("\nStarting Training: Model WITHOUT BatchNorm...")
    model_no_bn = FashionCNN(use_batchnorm=False).to(device)
    optimizer_no_bn = torch.optim.Adam(model_no_bn.parameters(), lr=best_lr)
    _, hist_no_bn = train_and_validate(
        model_no_bn,
        train_loader,
        test_loader,
        optimizer_no_bn,
        criterion,
        device,
        epochs=epochs,
    )

    print("\nTraining complete. You can now run the plotting cell.")
    return model_with_bn, model_no_bn, hist_with_bn, hist_no_bn
