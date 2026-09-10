import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import BrainTumorCNN, IMG_SIZE

TRAIN_DIR = "/content/Training"
TEST_DIR  = "/content/Testing"
BATCH     = 32
EPOCHS    = 40
LR        = 1e-3
VAL_FRAC  = 0.15
SEED      = 42

torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=20, translate=(0.1, 0.1),
                             scale=(0.9, 1.1), shear=10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])
eval_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

full_train = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
full_val   = datasets.ImageFolder(TRAIN_DIR, transform=eval_tf)
test_ds    = datasets.ImageFolder(TEST_DIR,  transform=eval_tf)

n_val = int(len(full_train) * VAL_FRAC)
n_tr  = len(full_train) - n_val
g = torch.Generator().manual_seed(SEED)
tr_idx, va_idx = random_split(range(len(full_train)), [n_tr, n_val], generator=g)

train_ds = torch.utils.data.Subset(full_train, tr_idx.indices)
val_ds   = torch.utils.data.Subset(full_val,   va_idx.indices)

train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=2, pin_memory=True)
val_dl   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=2, pin_memory=True)
test_dl  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False, num_workers=2, pin_memory=True)

model     = BrainTumorCNN().to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.3, patience=4, min_lr=1e-6)

best_val = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    correct = total = 0
    running = 0.0
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        running += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total   += y.size(0)
    train_acc = correct / total

    model.eval()
    vc = vt = 0
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(device), y.to(device)
            vc += (model(x).argmax(1) == y).sum().item()
            vt += y.size(0)
    val_acc = vc / vt
    scheduler.step(val_acc)

    if val_acc > best_val:
        best_val = val_acc
        torch.save(model.state_dict(), "brain_tumor_detector.pt")

model.load_state_dict(torch.load("brain_tumor_detector.pt"))
model.eval()
tc = tt = 0
with torch.no_grad():
    for x, y in test_dl:
        x, y = x.to(device), y.to(device)
        tc += (model(x).argmax(1) == y).sum().item()
        tt += y.size(0)
