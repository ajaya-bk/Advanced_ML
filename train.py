# train.py

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import model # Import your model definitions and constants

# --- Hyperparameters ---
LEARNING_RATE = 0.0002
BETA1 = 0.5
BATCH_SIZE = 128
NUM_EPOCHS = 50 
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- 1. Data Loading ---
transform = transforms.Compose([
    transforms.Resize(model.IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# Use CIFAR10 from torchvision (Data Source for Documentation)
dataset = datasets.CIFAR10(root='./data', download=True, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

# --- 2. Model Setup ---
netG = model.Generator().to(DEVICE)
netD = model.Discriminator().to(DEVICE)
netG.apply(model.weights_init)
netD.apply(model.weights_init)

criterion = nn.BCELoss() # Binary Cross-Entropy Loss
optimizerD = optim.Adam(netD.parameters(), lr=LEARNING_RATE, betas=(BETA1, 0.999))
optimizerG = optim.Adam(netG.parameters(), lr=LEARNING_RATE, betas=(BETA1, 0.999))

fixed_noise = torch.randn(64, model.NZ, 1, 1, device=DEVICE) # For visualization/saving

# --- 3. Training Loop ---
print("Starting Training Loop...")
G_losses = []
D_losses = []

for epoch in range(1, NUM_EPOCHS + 1):
    D_loss_total = 0.0
    G_loss_total = 0.0
    
    for i, data in enumerate(tqdm(dataloader, desc=f"Epoch {epoch}/{NUM_EPOCHS}")):
        
        # --- (1) Update D network: Maximize log(D(x)) + log(1 - D(G(z))) ---
        netD.zero_grad()
        real_cpu = data[0].to(DEVICE)
        b_size = real_cpu.size(0)
        label_real = torch.full((b_size,), 1.0, dtype=torch.float, device=DEVICE)
        label_fake = torch.full((b_size,), 0.0, dtype=torch.float, device=DEVICE)

        # Train D with real batch
        output = netD(real_cpu)
        errD_real = criterion(output, label_real)
        errD_real.backward()
        
        # Train D with fake batch
        noise = torch.randn(b_size, model.NZ, 1, 1, device=DEVICE)
        fake = netG(noise)
        output = netD(fake.detach()) # Detach G from computation history
        errD_fake = criterion(output, label_fake)
        errD_fake.backward()
        
        errD = errD_real + errD_fake
        optimizerD.step()
        
        # --- (2) Update G network: Maximize log(D(G(z))) ---
        netG.zero_grad()
        label_real_for_G = torch.full((b_size,), 1.0, dtype=torch.float, device=DEVICE) # G wants D to think fakes are real
        output = netD(fake) # Use the fake generated from the previous step
        errG = criterion(output, label_real_for_G)
        errG.backward()
        optimizerG.step()
        
        D_loss_total += errD.item()
        G_loss_total += errG.item()

    # Calculate average losses for the epoch
    avg_D_loss = D_loss_total / len(dataloader)
    avg_G_loss = G_loss_total / len(dataloader)
    G_losses.append(avg_G_loss)
    D_losses.append(avg_D_loss)

    print(f'Epoch [{epoch}/{NUM_EPOCHS}] D_Loss: {avg_D_loss:.4f}, G_Loss: {avg_G_loss:.4f}')

    # --- 4. Saving Checkpoint and Visualizing (Crucial for Annotation) ---
    if epoch % 5 == 0 or epoch == NUM_EPOCHS:
        # Save model checkpoint along with the last recorded losses
        torch.save({
            'epoch': epoch,
            'netG_state_dict': netG.state_dict(),
            'netD_state_dict': netD.state_dict(),
            'G_loss': avg_G_loss,
            'D_loss': avg_D_loss, # D_loss here is the critique loss
            'fixed_noise': fixed_noise
        }, f'checkpoints/netG_epoch_{epoch}.pth')
        
        print(f"Model saved at checkpoints/netG_epoch_{epoch}.pth")
        
print("Training complete!")