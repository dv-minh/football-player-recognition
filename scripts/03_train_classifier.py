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

# ----- resume: reload model, optimizer, epoch and best score from the previous run -----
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
    # ----- train -----
    model.train()
    total_loss = 0
    for images, teams, numbers in train_loader:
        images, teams, numbers = images.to(device), teams.to(device), numbers.to(device)
        team_out, number_out = model(images)

        loss = loss_fn(team_out, teams)                 # team: learned on EVERY image
        has_number = numbers != NO_NUMBER
        if has_number.any():                            # number: learned only on images where it is VISIBLE
            loss = loss + loss_fn(number_out[has_number], numbers[has_number])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # ----- evaluate on val -----
    model.eval()
    team_correct = number_correct = number_total = 0
    with torch.no_grad():
        for images, teams, numbers in val_loader:
            images, teams, numbers = images.to(device), teams.to(device), numbers.to(device)
            team_out, number_out = model(images)
            team_correct += (team_out.argmax(1) == teams).sum().item()
            has_number = numbers != NO_NUMBER
            number_correct += (number_out.argmax(1)[has_number] == numbers[has_number]).sum().item()
            number_total += has_number.sum().item()

    team_acc = team_correct / len(val_loader.dataset)
    number_acc = number_correct / number_total
    print(f"epoch {epoch}: loss {total_loss / len(train_loader):.3f} | "
          f"val team_acc {team_acc:.3f} | val number_acc {number_acc:.3f} ({number_total} images)")

    # ----- save -----
    if number_acc > best_number_acc:                    # best model -> used when running on video
        best_number_acc = number_acc
        torch.save(model.state_dict(), CLASSIFIER_PATH)
        print("  -> new best model, saved", CLASSIFIER_PATH)

    torch.save({                                        # latest checkpoint -> to resume next time
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_number_acc": best_number_acc,
    }, CLASSIFIER_LAST_PATH)