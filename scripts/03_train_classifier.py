import torch
from torch import nn
from torch.utils.data import DataLoader

from src.constants import (CLASSIFIER_LAST_PATH, CLASSIFIER_PATH, CLS_BATCH_SIZE, CLS_EPOCHS, CLS_LR, CLS_RESUME,
                           MODELS_DIR, NO_NUMBER)
from src.dataset import PlayerDataset
from src.model import PlayerClassifier

device = "cuda" if torch.cuda.is_available() else "cpu"
train_loader = DataLoader(PlayerDataset("train", train=True), batch_size=CLS_BATCH_SIZE, shuffle=True)
val_loader = DataLoader(PlayerDataset("val", train=False), batch_size=CLS_BATCH_SIZE)

model = PlayerClassifier().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=CLS_LR)
MODELS_DIR.mkdir(exist_ok=True)

# ----- Resume: reload model, optimizer, epoch and best score from the previous run -----
start_epoch = 1
best_number_acc = 0
if CLS_RESUME and CLASSIFIER_LAST_PATH.exists():
    checkpoint = torch.load(CLASSIFIER_LAST_PATH, map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    start_epoch = checkpoint["epoch"] + 1
    best_number_acc = checkpoint["best_number_acc"]
    print(f"Resuming from epoch {start_epoch} (previous best val number_acc: {best_number_acc:.3f})")
else:
    print("Training from scratch")

for epoch in range(start_epoch, start_epoch + CLS_EPOCHS):
    # ----- Train -----
    model.train()
    total_loss = 0
    for images, teams, numbers in train_loader:
        images = images.to(device)
        teams = teams.to(device)
        numbers = numbers.to(device)
        team_logits, number_logits = model(images)

        # Team is learned on EVERY image. Number only on images where it is visible
        loss = loss_fn(team_logits, teams)
        has_visible_number = numbers != NO_NUMBER
        if has_visible_number.any():
            number_loss = loss_fn(number_logits[has_visible_number], numbers[has_visible_number])
            loss = loss + number_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # ----- Evaluate on val -----
    model.eval()
    team_correct = 0
    number_correct = 0
    visible_number_count = 0
    with torch.no_grad():
        for images, teams, numbers in val_loader:
            images = images.to(device)
            teams = teams.to(device)
            numbers = numbers.to(device)
            team_logits, number_logits = model(images)

            team_is_correct = team_logits.argmax(1) == teams
            team_correct += team_is_correct.sum().item()

            number_is_correct = number_logits.argmax(1) == numbers
            has_visible_number = numbers != NO_NUMBER
            number_correct += number_is_correct[has_visible_number].sum().item()
            visible_number_count += has_visible_number.sum().item()

    team_acc = team_correct / len(val_loader.dataset)
    number_acc = number_correct / visible_number_count
    average_loss = total_loss / len(train_loader)
    print(f"epoch {epoch}: loss {average_loss:.3f} | "
          f"val team_acc {team_acc:.3f} | val number_acc {number_acc:.3f} ({visible_number_count} images)")

    # ----- Save -----
    if number_acc > best_number_acc:                    # best model: used by 03b and 06
        best_number_acc = number_acc
        torch.save(model.state_dict(), CLASSIFIER_PATH)
        print("  -> new best model, saved", CLASSIFIER_PATH)

    checkpoint = {                                      # latest state: to resume next time
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_number_acc": best_number_acc,
    }
    torch.save(checkpoint, CLASSIFIER_LAST_PATH)
