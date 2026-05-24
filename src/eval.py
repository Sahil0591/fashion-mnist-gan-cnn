import torch


def evaluate_gan_quality(gen_model, clf, device, latent_dim, num_samples=500):
    gen_model.eval()
    clf.eval()

    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim).to(device)
        fakes = gen_model(z)
        outputs = clf(fakes)
        full_probs = torch.softmax(outputs, dim=1)
        conf, pred = full_probs.max(dim=1)

    return full_probs.cpu().numpy(), conf.cpu().numpy(), pred.cpu().numpy()


def evaluate_cgan_quality(
    gen, clf, device, latent_dim, num_classes, samples_per_class=100
):
    gen.eval()
    clf.eval()

    labels = (
        torch.arange(num_classes)
        .repeat_interleave(samples_per_class)
        .to(device)
    )

    with torch.no_grad():
        z = torch.randn(labels.size(0), latent_dim).to(device)
        fakes = gen(z, labels)
        outputs = clf(fakes)
        full_probs = torch.softmax(outputs, dim=1)
        conf, pred = full_probs.max(dim=1)

    return (
        full_probs.cpu().numpy(),
        conf.cpu().numpy(),
        pred.cpu().numpy(),
        labels.cpu().numpy(),
    )
