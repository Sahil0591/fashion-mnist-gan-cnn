import torch
import torch.nn as nn

from .eval import evaluate_gan_quality


def train_gan(
    gen,
    disc,
    train_loader,
    device,
    clf,
    latent_dim,
    epochs=20,
    eval_every=5,
    lr=0.0002,
    betas=(0.5, 0.999),
    num_samples=500,
):
    g_optimizer = torch.optim.Adam(gen.parameters(), lr=lr, betas=betas)
    d_optimizer = torch.optim.Adam(disc.parameters(), lr=lr, betas=betas)
    criterion = nn.BCELoss()

    progression_stats = {"epoch": [], "mean_confidence": []}
    checkpoint_preds = {}
    checkpoint_confs = {}
    checkpoint_full_probs = {}
    checkpoint_imgs = {}

    print("Starting Task 2 GAN Training...")
    for epoch in range(epochs):
        gen.train()
        disc.train()

        for real_imgs, _ in train_loader:
            batch_size = real_imgs.size(0)
            real_imgs = real_imgs.to(device)

            d_optimizer.zero_grad()
            real_loss = criterion(
                disc(real_imgs), torch.ones(batch_size, 1).to(device)
            )

            z = torch.randn(batch_size, latent_dim).to(device)
            fake_imgs = gen(z).detach()
            fake_loss = criterion(
                disc(fake_imgs), torch.zeros(batch_size, 1).to(device)
            )

            d_loss = real_loss + fake_loss
            d_loss.backward()
            d_optimizer.step()

            g_optimizer.zero_grad()
            z2 = torch.randn(batch_size, latent_dim).to(device)
            fresh_fakes = gen(z2)
            g_loss = criterion(
                disc(fresh_fakes), torch.ones(batch_size, 1).to(device)
            )
            g_loss.backward()
            g_optimizer.step()

        if (epoch + 1) % eval_every == 0:
            full_probs, conf, pred = evaluate_gan_quality(
                gen, clf, device, latent_dim, num_samples=num_samples
            )
            mean_conf = conf.mean()
            progression_stats["epoch"].append(epoch + 1)
            progression_stats["mean_confidence"].append(float(mean_conf))
            checkpoint_preds[epoch + 1] = pred
            checkpoint_confs[epoch + 1] = conf
            checkpoint_full_probs[epoch + 1] = full_probs

            with torch.no_grad():
                sample_z = torch.randn(16, latent_dim).to(device)
                sample_imgs = gen(sample_z).cpu()
            checkpoint_imgs[epoch + 1] = sample_imgs

            print(
                f"Epoch {epoch + 1} | D: {d_loss.item():.4f} "
                f"G: {g_loss.item():.4f} | conf: {mean_conf:.4f}"
            )

    print("Training Complete!")
    return (
        progression_stats,
        checkpoint_preds,
        checkpoint_confs,
        checkpoint_full_probs,
        checkpoint_imgs,
    )
