# Generating Fashion Images with a DCGAN

A **Deep Convolutional Generative Adversarial Network (DCGAN)** that learns to draw new clothing images from the Fashion-MNIST dataset.

<img src="images/dcgan_training.gif" width="380" alt="Images generated after each training epoch">

## Why generative models?

Generative models learn the patterns in a dataset and create new, realistic samples from them. They can produce images, sound and text, imitate an artist's style, or create extra training data where real data are scarce or expensive, for example in medicine.

## How a GAN works

A GAN trains two networks against each other:

| Network | Role | Architecture here |
|---|---|---|
| **Generator** ("artist") | Turns 100 random numbers into a 28 × 28 image | Dense layer → two transposed convolutions, batch normalisation, `tanh` output |
| **Discriminator** ("art critic") | Decides whether an image is real or generated | Two convolutions with LeakyReLU and dropout, `sigmoid` output |

As the critic gets better at spotting fakes, the artist has to produce more realistic images. In a **DCGAN**, both networks are convolutional.

## Data

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist): 60,000 training images (28 × 28, grayscale) of 10 kinds of clothing, such as T-shirts, trousers, pullovers, sneakers and bags. It is downloaded automatically by Keras.

## Training

- 10 epochs, batch size 32, RMSprop optimiser for both networks
- Each step first updates the discriminator on real and generated images, then the generator
- The same 25 noise vectors are turned into images after each epoch, to follow the progress

## Results

After 10 epochs (about 15 minutes on a laptop CPU), the generator draws recognisable shirts, pullovers, trousers and sneakers. The discriminator and generator losses stay close to each other (about 1.1–1.3), so neither network dominates.

<img src="images/epoch_010.png" width="380" alt="Images generated after 10 epochs">

## How to run

```bash
pip install -r requirements.txt
jupyter notebook dcgan_fashion_mnist.ipynb
```

A GPU (for example in Google Colab) makes the training much faster.

## References

- Goodfellow et al. (2014). [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661)
- Radford, Metz and Chintala (2015). [Unsupervised Representation Learning with Deep Convolutional GANs](https://arxiv.org/abs/1511.06434)
- TensorFlow tutorial: [Deep Convolutional Generative Adversarial Network](https://www.tensorflow.org/tutorials/generative/dcgan)
- Coursera project: [Generate Synthetic Images with DCGANs in Keras](https://www.coursera.org/projects/generative-adversarial-networks-keras)

## Tech stack

Python, TensorFlow / Keras, NumPy, matplotlib
