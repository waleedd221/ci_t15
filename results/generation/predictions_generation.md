
# Milestone 2 - Predictions

Author: Hana Alaa

## Task 3 - Image Generation

- Sampling from the fitted Gaussian distribution is expected
  to produce more realistic images than standard normal sampling.
- Class-conditional Gaussian sampling is expected to improve
  agreement between generated images and their intended classes.
- The fitted distribution is expected to achieve a lower FID.

## Task 4 - VAE-GAN

- Adding a discriminator is expected to improve image sharpness
  and realism.
- The VAE-GAN is expected to achieve a lower FID than the VAE.
- Reconstruction error may increase because of the trade-off
  between reconstruction and adversarial objectives.


## Follow-up VAE-GAN Experiment

The initial adversarial weight of 20 produced visible
grid-like artifacts and increased FID.

Reducing the adversarial weight to 5 is expected to
reduce these artifacts and improve FID compared with
the first VAE-GAN experiment.


## Third VAE-GAN Experiment

Reducing the discriminator learning rate from
0.0001 to 0.00001 is expected to improve the balance
between the generator and discriminator.

All other parameters remain identical to the
first VAE-GAN experiment.

We expect improved adversarial training stability
and a lower FID compared with the previous GAN runs.
