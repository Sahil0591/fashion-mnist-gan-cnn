import torch
import torch.nn as nn

from .eval import evaluate_cgan_quality


def train_cgan(
    cgen,
    cdisc,
    train_loader,
    device,
    clf,
    latent_dim,
    num_classes,
    epochs=20,
    eval_every=5,
    lr=0.0002,
    betas=(0.5, 0.999),
    samples_per_class=50,
):
    cg_optimizer = torch.optim.Adam(cgen.parameters(), lr=lr, betas=betas)
    cd_optimizer = torch.optim.Adam(cdisc.parameters(), lr=lr, betas=betas)
    criterion = nn.BCELoss()

    cgan_stats = {"epoch": [], "mean_confidence": [], "accuracy": []}
    cgan_checkpoint_preds = {}
    cgan_checkpoint_confs = {}
    cgan_checkpoint_full_probs = {}
    cgan_checkpoint_imgs = {}

    for epoch in range(epochs):
        cgen.train()
        cdisc.train()

        for real_imgs, true_labels in train_loader:
            batch_size = real_imgs.size(0)
            real_imgs = real_imgs.to(device)
            true_labels = true_labels.to(device)

            cd_optimizer.zero_grad()
            real_loss = criterion(
                cdisc(real_imgs, true_labels),
                torch.ones(batch_size, 1).to(device),
            )

            z = torch.randn(batch_size, latent_dim).to(device)
            fake_labels = torch.randint(0, num_classes, (batch_size,)).to(device)
            fake_imgs = cgen(z, fake_labels).detach()
            fake_loss = criterion(
                cdisc(fake_imgs, fake_labels),
                torch.zeros(batch_size, 1).to(device),
            )

            d_loss = real_loss + fake_loss
            d_loss.backward()
            cd_optimizer.step()

            cg_optimizer.zero_grad()
            z2 = torch.randn(batch_size, latent_dim).to(device)
            fake_labels2 = torch.randint(0, num_classes, (batch_size,)).to(device)
            fresh_fakes = cgen(z2, fake_labels2)
            g_loss = criterion(
                cdisc(fresh_fakes, fake_labels2),
                torch.ones(batch_size, 1).to(device),
            )
            g_loss.backward()
            cg_optimizer.step()

        if (epoch + 1) % eval_every == 0:
            probs, conf, pred, targ = evaluate_cgan_quality(
                cgen,
                clf,
                device,
                latent_dim,
                num_classes,
                samples_per_class=samples_per_class,
            )
            mean_conf = conf.mean()
            accuracy = (pred == targ).mean() * 100
            cgan_stats["epoch"].append(epoch + 1)
            cgan_stats["mean_confidence"].append(float(mean_conf))
            cgan_stats["accuracy"].append(float(accuracy))
            cgan_checkpoint_preds[epoch + 1] = pred
            cgan_checkpoint_confs[epoch + 1] = conf
            cgan_checkpoint_full_probs[epoch + 1] = probs

            with torch.no_grad():
                sample_labels = torch.arange(num_classes).repeat(2).to(device)[:16]
                sample_z = torch.randn(16, latent_dim).to(device)
                sample_imgs = cgen(sample_z, sample_labels).cpu()
            cgan_checkpoint_imgs[epoch + 1] = sample_imgs

            print(
                f"Epoch {epoch + 1} | D: {d_loss.item():.4f} "
                f"G: {g_loss.item():.4f} | conf: {mean_conf:.4f} "
                f"acc: {accuracy:.1f}%"
            )

    print("Task 3 Training Complete!")
    return (
        cgan_stats,
        cgan_checkpoint_preds,
        cgan_checkpoint_confs,
        cgan_checkpoint_full_probs,
        cgan_checkpoint_imgs,
    )
