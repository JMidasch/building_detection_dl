import os
import csv
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import random
from tqdm.auto import tqdm
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
import segmentation_models_pytorch as smp
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts 
import rasterio
from rasterio.windows import Window

# ==========================================
# 1. CONFIGURATION
# ==========================================
BASE_DIR = r".../data"
RGB_DIR = os.path.join(BASE_DIR, "rgb_cog") 
MASK_DIR = os.path.join(BASE_DIR, "masks")
LOG_DIR = r".../logs"

WORKERS = 15        
BATCH_SIZE = 128    
INITIAL_LR = 3e-4 
MIN_LR = 1e-6       
EPOCHS = 300        
CHIP_SIZE = 384     
TARGET_SIZE = 256   
os.makedirs(LOG_DIR, exist_ok=True)
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ==========================================
# 2. DATASET (DYNAMIC TIFF LOADER)
# ==========================================
class DynamicBuildingDataset(Dataset):
    def __init__(self, image_paths, mask_dir, chip_size=384, samples_per_image=50):
        self.image_paths = image_paths
        self.mask_dir = mask_dir
        self.chip_size = chip_size
        self.samples_per_image = samples_per_image 
        
    def __len__(self):
        return len(self.image_paths) * self.samples_per_image
        
    def __getitem__(self, idx):
        img_idx = idx // self.samples_per_image
        img_path = self.image_paths[img_idx]
        base_name = os.path.basename(img_path)
        mask_path = os.path.join(self.mask_dir, f"mask_{base_name}")
        
        with rasterio.open(img_path) as src_img, rasterio.open(mask_path) as src_mask:
            max_y = src_img.height - self.chip_size
            max_x = src_img.width - self.chip_size
            
            for _ in range(10):
                y = random.randint(0, max_y)
                x = random.randint(0, max_x)
                window = Window(x, y, self.chip_size, self.chip_size)
                
                mask_chip = src_mask.read(1, window=window)
                has_buildings = mask_chip.any()
                
                if has_buildings or random.random() < 0.10:
                    break
            
            img_chip = src_img.read([1, 2, 3], window=window)
            
            img_tensor = torch.from_numpy(img_chip).float() / 255.0
            mask_tensor = torch.from_numpy(mask_chip).float().unsqueeze(0)
            
            return img_tensor, mask_tensor

# ==========================================
# 3. METRICS & LOSS
# ==========================================
def calculate_metrics(logits, targets, threshold=0.5):
    preds = (torch.sigmoid(logits) > threshold).float().reshape(-1)
    targets_bin = (targets > threshold).float().reshape(-1) 
    
    tp = (preds * targets_bin).sum().item()
    fp = (preds * (1 - targets_bin)).sum().item()
    fn = ((1 - preds) * targets_bin).sum().item()
    return tp, fp, fn

class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        
        probas = torch.sigmoid(logits)
        probas = probas.reshape(-1)
        targets = targets.reshape(-1)
        
        intersection = (probas * targets).sum()
        dice_score = (2. * intersection + self.smooth) / (probas.sum() + targets.sum() + self.smooth)
        dice_loss = 1 - dice_score
        
        return bce_loss + dice_loss

# ==========================================
# 4. EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    
    all_image_paths = glob.glob(os.path.join(RGB_DIR, "*.tif")) + glob.glob(os.path.join(RGB_DIR, "*.TIF"))
    if not all_image_paths:
        raise ValueError(f"CRITICAL ERROR: No TIFF files found in {RGB_DIR}")
        
    random.shuffle(all_image_paths)
    
    train_size = int(0.8 * len(all_image_paths))
    train_paths = all_image_paths[:train_size]
    val_paths = all_image_paths[train_size:]

    print(f"Training on {len(train_paths)} images, Validating on {len(val_paths)} images.")

    train_dataset = DynamicBuildingDataset(train_paths, MASK_DIR, chip_size=CHIP_SIZE, samples_per_image=50)
    val_dataset = DynamicBuildingDataset(val_paths, MASK_DIR, chip_size=CHIP_SIZE, samples_per_image=20)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=WORKERS, persistent_workers=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=WORKERS, persistent_workers=True, pin_memory=True)

    # --- PRE-TRAINED RESNET18 U-NET ---
    model = smp.Unet(
        encoder_name="resnet18", 
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None
    ).to(device)
    
    criterion = BCEDiceLoss()

    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': 1e-5},
        {'params': model.decoder.parameters(), 'lr': INITIAL_LR},
        {'params': model.segmentation_head.parameters(), 'lr': INITIAL_LR},
    ], weight_decay=1e-1)
    
    # --- WARM RESTARTS SCHEDULER ---
    scheduler = CosineAnnealingWarmRestarts(
        optimizer, 
        T_0=42, 
        T_mult=2, 
        eta_min=MIN_LR
    )

    run_id = 1
    while os.path.exists(os.path.join(LOG_DIR, f"training_history_buildings_{run_id}.csv")):
        run_id += 1

    csv_path = os.path.join(LOG_DIR, f"training_history_buildings_{run_id}.csv")
    print(f"Logging training metrics to: {csv_path}")

    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'LR', 'Train_Loss', 'Val_Loss', 'Train_IoU', 'Val_IoU', 'Train_F1', 'Val_F1', 'Train_Precision', 'Val_Precision', 'Train_Recall', 'Val_Recall'])

    best_val_iou = 0.0 
    eps = 1e-7 
    scaler = torch.amp.GradScaler('cuda')

    for epoch in range(EPOCHS):
        # --- TRAINING PHASE ---
        model.train()
        train_loss, train_tp, train_fp, train_fn = 0.0, 0, 0, 0
        current_lr = optimizer.param_groups[1]['lr'] 
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)
        for features, labels in train_pbar:
            features, labels = features.to(device), labels.to(device)
            
            # --- 1. SPATIAL AUGMENTATIONS ---
            angle = random.uniform(0, 360)
            features = TF.rotate(features, angle, interpolation=InterpolationMode.BILINEAR)
            labels = TF.rotate(labels, angle, interpolation=InterpolationMode.NEAREST)
            
            h, w = features.shape[2], features.shape[3]
            y_offset = random.randint(0, h - TARGET_SIZE)
            x_offset = random.randint(0, w - TARGET_SIZE)
            features = features[:, :, y_offset:y_offset+TARGET_SIZE, x_offset:x_offset+TARGET_SIZE]
            labels = labels[:, :, y_offset:y_offset+TARGET_SIZE, x_offset:x_offset+TARGET_SIZE]

            if random.random() > 0.5:
                features, labels = torch.flip(features, dims=[3]), torch.flip(labels, dims=[3])
            if random.random() > 0.5:
                features, labels = torch.flip(features, dims=[2]), torch.flip(labels, dims=[2])
                
            if random.random() > 0.5:
                scale = torch.empty(features.shape[0], 1, 1, 1, device=device).uniform_(0.85, 1.15)
                features = features * scale

            # --- 2. PHOTOMETRIC AUGMENTATIONS (COLOR/LIGHT) ---
            if random.random() > 0.5:
                factor = random.uniform(0.7, 1.3)
                features = TF.adjust_brightness(features, factor)
                
            if random.random() > 0.5:
                factor = random.uniform(0.7, 1.3)
                features = TF.adjust_contrast(features, factor)
                
            if random.random() > 0.5:
                factor = random.uniform(0.7, 1.3)
                features = TF.adjust_saturation(features, factor)
                
            if random.random() > 0.3: # 30% chance for slight blur
                sigma = random.uniform(0.1, 1.5)
                features = TF.gaussian_blur(features, kernel_size=[3, 3], sigma=[sigma, sigma])

            # --- 3. DESTRUCTIVE AUGMENTATIONS (NOISE/CUTOUT) ---
            if random.random() > 0.5:
                noise = torch.randn_like(features) * 0.05
                features = torch.clamp(features + noise, 0.0, 1.0)

            if random.random() > 0.5:
                cut_size = 32
                y = random.randint(0, TARGET_SIZE - cut_size)
                x = random.randint(0, TARGET_SIZE - cut_size)
                features[:, :, y:y+cut_size, x:x+cut_size] = 0
                
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                outputs = model(features)
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            tp, fp, fn = calculate_metrics(outputs.detach(), labels)
            train_tp += tp; train_fp += fp; train_fn += fn
            train_pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        avg_train_loss = train_loss / len(train_loader)
        train_iou = train_tp / (train_tp + train_fp + train_fn + eps)
        train_f1 = (2 * train_tp) / ((2 * train_tp) + train_fp + train_fn + eps)
        train_precision = train_tp / (train_tp + train_fp + eps)
        train_recall = train_tp / (train_tp + train_fn + eps)
        
        # --- VALIDATION PHASE ---
        model.eval()
        val_loss, val_tp, val_fp, val_fn = 0.0, 0, 0, 0
        
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]", leave=False)
        with torch.no_grad():
            for features, labels in val_pbar:
                features, labels = features.to(device), labels.to(device)
                
                h, w = features.shape[2], features.shape[3]
                y_offset = (h - TARGET_SIZE) // 2
                x_offset = (w - TARGET_SIZE) // 2
                features = features[:, :, y_offset:y_offset+TARGET_SIZE, x_offset:x_offset+TARGET_SIZE]
                labels = labels[:, :, y_offset:y_offset+TARGET_SIZE, x_offset:x_offset+TARGET_SIZE]
                
                with torch.amp.autocast('cuda'):
                    outputs = model(features)
                    loss = criterion(outputs, labels)
                    
                val_loss += loss.item()
                tp, fp, fn = calculate_metrics(outputs, labels)
                val_tp += tp; val_fp += fp; val_fn += fn
                val_pbar.set_postfix({'loss': f"{loss.item():.4f}"})
                
        avg_val_loss = val_loss / len(val_loader)
        val_iou = val_tp / (val_tp + val_fp + val_fn + eps)
        val_f1 = (2 * val_tp) / ((2 * val_tp) + val_fp + val_fn + eps)
        val_precision = val_tp / (val_tp + val_fp + eps)
        val_recall = val_tp / (val_tp + val_fn + eps)
        
        with open(csv_path, mode='a', newline='') as f:
            csv.writer(f).writerow([epoch+1, current_lr, avg_train_loss, avg_val_loss, train_iou, val_iou, train_f1, val_f1, train_precision, val_precision, train_recall, val_recall])
        
        scheduler.step()

        # --- PRINT SUMMARY & MODEL SAVING ---
        print(f"\nEpoch [{epoch+1}/{EPOCHS}] | LR: {current_lr:.2e}")
        print(f"  Train -> Loss: {avg_train_loss:.4f} | IoU: {train_iou:.4f} | F1: {train_f1:.4f} | P/R: {train_precision:.4f}/{train_recall:.4f}")
        print(f"  Val   -> Loss: {avg_val_loss:.4f} | IoU: {val_iou:.4f} | F1: {val_f1:.4f} | P/R: {val_precision:.4f}/{val_recall:.4f}")
        
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), "best_resnet18_buildings_wr.pth")
            print(f"  -> Saved new best model! (IoU: {best_val_iou:.4f})")

    print(f"\nTraining Complete! You can find the full metric history in {csv_path}")