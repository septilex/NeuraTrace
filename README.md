<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo.svg" alt="NeuroTrace" width="560">
</picture>

### See how a neural network thinks.

Write a number and watch a small neural network read it, neuron by neuron.<br>
Built from scratch with NumPy and plain JavaScript. One HTML file, no server.

**[Download the app](https://raw.githubusercontent.com/septilex/NeuraTrace/HEAD/Digits.html)** (save the link as `Digits.html`, then open it) · [Screenshots](#screenshots) · [How it works](#how-the-neural-network-works) · [Run it](#installation-and-setup) · [Architecture](docs/ARCHITECTURE.md)

<img src="screenshots/01-drawing-69.png" alt="The NeuroTrace app reading a handwritten 69. The drawing is on the left, the network is in the middle and the answer, 69 at 99.8% sure, is on the right." width="100%">

| Held-out accuracy | Learned numbers | Training time | Runtime dependencies |
| :---: | :---: | :---: | :---: |
| **97.78%** (352 of 360) | **2,778** | **about 13 seconds** on a laptop | **none** |

</div>

## Contents

- [Overview](#overview)
- [What NeuroTrace does](#what-neurotrace-does)
- [Key features](#key-features)
- [Screenshots](#screenshots)
- [How the neural network works](#how-the-neural-network-works): [architecture](#neural-network-architecture), [forward propagation](#forward-propagation), [ReLU](#relu-activation), [softmax](#softmax-and-prediction), [backpropagation](#backpropagation-and-training)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Model parameters](#model-parameters)
- [Training results and accuracy](#training-results-and-accuracy)
- [Technology stack](#technology-stack)
- [Project architecture](#project-architecture) and [important files](#important-files)
- [Installation and setup](#installation-and-setup), [running](#running-the-application), [retraining](#retraining-the-model), [testing](#testing)
- [Limitations](#limitations) and [future improvements](#future-improvements)
- [License and acknowledgements](#license-and-acknowledgements)

## Overview

NeuroTrace is a handwritten digit classifier that shows its work. Most demos give you an answer. This one also shows the 64 pixels the network receives, which of its 48 hidden neurons respond, which connections carry the signal and how the ten final scores compare.

There are two parts:

1. **A training script**, [`train.py`](train.py). It builds and trains the network with NumPy. Forward propagation, backpropagation and the Adam optimizer are written out by hand, with no machine learning framework doing the learning.
2. **An interactive page**, [`Digits.html`](Digits.html). It holds the trained model and runs it in plain JavaScript, so everything you see is calculated live on your own device.

The network is small on purpose. With 2,778 learned numbers, you can inspect every one of them.

## What NeuroTrace does

You write a number from 0 to 99. As you draw, the page:

1. finds one or two digits in your strokes;
2. shrinks each digit to an 8 × 8 grid of brightness values;
3. passes those 64 values through two hidden layers and an output layer;
4. shows the predicted digit, its confidence and the signal that produced it.

You can then point at any neuron to see the exact sum behind it, browse the 360 test images the network never trained on, or replay how its output weights changed over 45 rounds of training.

## Key features

**Draw and predict**

- Write with a mouse, pen or finger. The prediction updates with every movement.
- Read one digit or two. Select either numeral to see how that digit was read.
- Undo strokes, clear the paper and return to any of your last five drawings.

**Look inside**

- See all 2,720 connections, with the strongest signals for the current input highlighted.
- Inspect any pixel, neuron or output: its weights, what each input contributed, its bias and its total.
- Compare the probabilities of all ten digits.

**Check the results**

- Browse all 360 held-out test images, with the 8 misread ones marked in yellow.
- Send any of them through the network with one click.

**Replay the training**

- Move through all 45 epochs and watch loss, accuracy and the last 160 weights change.
- Select one weight and follow its value from start to finish.

**Use it anywhere**

- Works offline, adapts to phones and desktops, and supports the keyboard.
- Turns its animation off if your system asks for reduced motion.

| Key | Action | Key | Action |
| :---: | --- | :---: | --- |
| <kbd>C</kbd> | Clear the paper | <kbd>Z</kbd> | Undo a stroke |
| <kbd>N</kbd> | Next test sample | <kbd>M</kbd> | View a mistake |
| <kbd>P</kbd> | Play or pause the demo | <kbd>F</kbd> | Full screen |

## Screenshots

Every picture below was captured from the running app with its real model.

### Inside a neuron

Point at a neuron to see its weights and the sum behind its output. Here, neuron 3 in the second hidden layer adds up its inputs (+9.251), applies its bias (−0.033) and passes on 9.218.

<img src="screenshots/02-neuron-inspector.png" alt="The inspector open on layer 2, neuron 3, showing its weights, each weight multiplied by its input, the bias and the total." width="100%">

### A signal on its way

<img src="screenshots/03-signal-travelling.png" alt="A test image of a 5 partway through the network. The hidden layers are lit and the ten outputs are still empty." width="100%">

### When it gets one wrong

The network is 85.8% sure that this 8 is a 9. Its second guess, at 13.4%, is the correct one.

<img src="screenshots/04-misread-digit.png" alt="A test image labelled 8 that the network reads as 9 with 85.8% confidence." width="100%">

### Test results

<img src="screenshots/05-test-results.png" alt="The last five drawings, all 360 held-out test digits in ten rows, and the eight misread digits listed below them." width="100%">

### Training dashboard

<img src="screenshots/06-training-dashboard.png" alt="Training loss and accuracy over 45 epochs, beside a map of the last 160 weights and the history of one selected weight." width="100%">

<table>
  <tr>
    <th width="64%">Weight map at epoch 20</th>
    <th width="36%">On a phone</th>
  </tr>
  <tr>
    <td valign="top"><img src="screenshots/07-weight-map.png" alt="The map of the 160 output weights at epoch 20, with the weight from neuron 10 to digit 4 selected."></td>
    <td valign="top"><img src="screenshots/09-mobile.png" alt="NeuroTrace on a phone-sized screen reading a handwritten 69."></td>
  </tr>
</table>

### Model details

<img src="screenshots/08-model-details.png" alt="The details section: learned numbers per layer, preprocessing, limits, training, data and keyboard shortcuts." width="100%">

<details>
<summary><b>See the whole page in one picture</b></summary>
<br>
<img src="screenshots/10-full-page.png" alt="The complete NeuroTrace page from header to details." width="100%">
</details>

## How the neural network works

A neural network is a chain of simple sums. Each neuron multiplies its inputs by its weights, adds them up, adds a bias and passes on the result. Training finds weights that turn pixels into the right digit.

```mermaid
flowchart LR
    A["Handwritten<br>drawing"] --> B["8 × 8 pixels<br>64 values"]
    B --> C["Hidden layer 1<br>32 neurons, ReLU"]
    C --> D["Hidden layer 2<br>16 neurons, ReLU"]
    D --> E["Output layer<br>10 scores"]
    E --> F["Softmax<br>10 probabilities"]
    F --> G["Prediction<br>0 to 9"]

    classDef paper fill:#fff9ec,stroke:#0a0d33,color:#0a0d33
    classDef layer fill:#3a50f5,stroke:#0a0d33,color:#ffffff
    classDef answer fill:#ffe14d,stroke:#0a0d33,color:#0a0d33
    class A,B paper
    class C,D,E,F layer
    class G answer
```

### Neural network architecture

| Layer | Size | Function | Weights | Biases | Learned numbers |
| --- | :---: | --- | ---: | ---: | ---: |
| Input | 64 | 8 × 8 brightness values | – | – | 0 |
| Hidden 1 | 32 | ReLU | 64 × 32 = 2,048 | 32 | 2,080 |
| Hidden 2 | 16 | ReLU | 32 × 16 = 512 | 16 | 528 |
| Output | 10 | Softmax | 16 × 10 = 160 | 10 | 170 |
| **Total** | | | **2,720** | **58** | **2,778** |

Every neuron is connected to every neuron in the next layer. The network has no convolutions, dropout or normalization layers.

### Forward propagation

Making a prediction is called a forward pass. For an input $x$ of 64 values, with the weight matrices and biases named as they are in the code:

$$h = \mathrm{ReLU}(xW + b) \qquad k = \mathrm{ReLU}(hV + c) \qquad z = kU + d \qquad p = \mathrm{softmax}(z)$$

| Symbol | Meaning | Shape |
| :---: | --- | :---: |
| $x$ | Input pixels | 64 |
| $h$ | First hidden layer | 32 |
| $k$ | Second hidden layer | 16 |
| $z$ | Raw output scores | 10 |
| $p$ | Probabilities for digits 0 to 9 | 10 |

This is the complete inference code in the browser, with line breaks added for reading:

```js
function dense(x, w, b) {
  return b.map((a, j) => x.reduce((sum, val, i) => sum + val * w[i][j], a))
}

function infer(x) {
  const relu = v => Math.max(0, v),
        h = dense(x, W, b).map(relu),
        k = dense(h, V, c).map(relu),
        z = dense(k, U, d),
        p = z.map(v => Math.exp(v - Math.max(...z))),
        s = p.reduce((a, b) => a + b)
  return [x, h, k, p.map(v => v / s)]
}
```

### ReLU activation

$$\mathrm{ReLU}(v) = \max(0, v)$$

ReLU keeps positive totals and turns negative ones into zero. A neuron that outputs zero adds nothing to the next layer, so different digits switch on different groups of neurons. The app labels each hidden layer with the number of neurons that are active.

Without a step like this, three layers of sums would collapse into one, and the network could only learn a linear rule.

### Softmax and prediction

$$p_i = \frac{e^{z_i - \max(z)}}{\sum_{j=0}^{9} e^{z_j - \max(z)}}$$

Softmax turns the ten raw scores into positive numbers that add up to 100%. The prediction is the digit with the largest one. Subtracting the largest score first leaves the answer unchanged and prevents overflow.

For two digits, the network runs once for each. The confidence shown for the pair is the two probabilities multiplied together.

### Backpropagation and training

Training repeats one loop: predict, measure the error, work out how each weight contributed to it, then adjust every weight slightly.

```mermaid
flowchart LR
    A["Mini-batch of<br>about 80 images"] --> B["Forward pass"]
    B --> C["Cross-entropy<br>loss"]
    C --> D["Backpropagation"]
    D --> E["Adam updates<br>2,778 numbers"]
    E -- "90 batches per epoch, 45 epochs" --> A

    classDef step fill:#3a50f5,stroke:#0a0d33,color:#ffffff
    classDef start fill:#fff9ec,stroke:#0a0d33,color:#0a0d33
    class A start
    class B,C,D,E step
```

The loss is cross-entropy, which is large when the network gives the correct digit a low probability. With softmax, its gradient at the output is the prediction minus the true answer $Y$, averaged over the batch of size $B$. Backpropagation carries that error back through each layer:

$$e = \frac{p - Y}{B} \qquad f = (e\,U^{\top}) \odot [k > 0] \qquad g = (f\,V^{\top}) \odot [h > 0]$$

Each weight gradient is the layer's input multiplied by the error at its output. In [`train.py`](train.py), that is:

```python
e = (p-Y[idx])/len(idx)
f = (e@U.T)*(k>0)
g = (f@V.T)*(h>0)
grads = [x.T@g,g.sum(0),h.T@f,f.sum(0),k.T@e,e.sum(0)]
```

| Setting | Value |
| --- | --- |
| Optimizer | Adam with bias correction, written in NumPy |
| Learning rate | 0.003 |
| Adam β₁, β₂, ε | 0.9, 0.999, 10⁻⁸ |
| Epochs | 45 |
| Mini-batches per epoch | 90 (79 or 80 images each) |
| Starting weights | Normal distribution scaled by √(2 / inputs), known as He initialization |
| Starting biases | 0 |
| Random seed | 42 |

## Dataset and preprocessing

The project uses the copy of [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) that ships with scikit-learn: 1,797 grayscale images, each 8 × 8 pixels with brightness values from 0 to 16.

**For training**

| Step | Result |
| --- | --- |
| Divide by 16 | Brightness from 0 to 1 |
| Hold back 360 images, balanced across the digits | 1,437 images left for training |
| Add four shifted copies of each training image: 0.55 pixels left and right, 0.35 pixels up and down | **7,185** training images |

The 360 test images are never shifted and never used for training.

**For your drawing**

Your strokes have to look like those images, so the page:

1. groups the strokes into one or two digits, using their overlap and the gap between them;
2. crops each digit to its ink;
3. scales it to fit within 6.3 × 7.7 cells and centers it on the 8 × 8 grid;
4. adds up the ink in each cell, multiplies it by 1.32 and limits it to 1.

## Model parameters

- The model has **2,778** learned numbers: 2,720 weights and 58 biases.
- They are rounded to seven decimal places and stored as JSON inside `Digits.html`.
- The app only reads them. Drawing never changes the model.
- The file also holds the 360 test images with their labels, the loss and accuracy for each epoch, and 46 snapshots of the output weights: one from before training and one after each epoch.

The weight pictures are Hinton diagrams. Light squares are positive weights, dark squares are negative, and a larger square means a stronger weight.

## Training results and accuracy

**352 of 360 held-out images are read correctly: 97.78%.**

| Epoch | Training loss | Training accuracy |
| ---: | ---: | ---: |
| 1 | 0.5879 | 84.24% |
| 2 | 0.3088 | 91.12% |
| 5 | 0.1499 | 95.10% |
| 10 | 0.0930 | 97.01% |
| 20 | 0.0409 | 98.90% |
| 30 | 0.0243 | 99.36% |
| 45 | 0.0142 | 99.65% |

Training loss and accuracy are measured on the 7,185 training images at the end of each epoch.

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Test images | 36 | 36 | 35 | 37 | 36 | 37 | 36 | 36 | 35 | 36 |
| Read correctly | 35 | 36 | 35 | 36 | 36 | 37 | 35 | 36 | 31 | 35 |

Half of the eight mistakes are 8s: two read as 1, one as 5 and one as 9. The others are 0 read as 4, 3 as 9, 6 as 8 and 9 as 7.

## Technology stack

| Part | Built with |
| --- | --- |
| Training | Python, NumPy |
| Dataset and split | scikit-learn |
| Shifted training copies | SciPy |
| Page | HTML, CSS and JavaScript, with no framework or library |
| Graphics | Canvas 2D for the network, drawings and weight maps; SVG for charts and the logo |
| Tests and template build | Node.js, using only its built-in modules |

## Project architecture

```mermaid
flowchart LR
    data["scikit-learn<br>digits"] --> train["train.py"]
    view["viewer.html<br>page template"] --> train
    view --> build["build.cjs"]
    train -- "new model" --> app["Digits.html<br>finished app"]
    build -- "same model, new page" --> app
    app --> browser["Your browser"]
    app --> test["test.cjs"]

    classDef file fill:#3a50f5,stroke:#0a0d33,color:#ffffff
    classDef source fill:#fff9ec,stroke:#0a0d33,color:#0a0d33
    classDef result fill:#ffe14d,stroke:#0a0d33,color:#0a0d33
    class train,build,test file
    class data,view,browser source
    class app result
```

```text
NeuraTrace/
├── Digits.html          The finished app. Open this one.
├── viewer.html          Page template, without the model
├── train.py             Trains the network and builds Digits.html
├── build.cjs            Rebuilds Digits.html without retraining
├── test.cjs             Automated checks
├── requirements.txt     Pinned Python packages
├── assets/              Logo, symbol and favicon as SVG
├── docs/
│   └── ARCHITECTURE.md  How the app is put together
└── screenshots/         The pictures in this README
```

### Important files

| File | What it does |
| --- | --- |
| [`Digits.html`](Digits.html) | The complete app in one file: page, styles, code, font, logo, model and test images. Generated, so edit `viewer.html` instead. |
| [`viewer.html`](viewer.html) | The source of the page. The word `MODEL_DATA` marks where the trained model goes. |
| [`train.py`](train.py) | Loads the data, trains the network, tests it and writes `Digits.html`. |
| [`build.cjs`](build.cjs) | Takes the model from `Digits.html` and puts it into the current `viewer.html`. |
| [`test.cjs`](test.cjs) | Runs the page's own code against a stand-in page and checks the results. |
| [`assets/`](assets) | `logo.svg`, `logo-dark.svg` for dark backgrounds, `mark.svg` and `favicon.svg`. The page includes its own copies. |

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how drawing, prediction, graphics and replay work together.

## Installation and setup

To use the app, you only need a web browser.

```bash
git clone https://github.com/septilex/NeuraTrace.git
cd NeuraTrace
```

You can also choose **Code → Download ZIP** on GitHub and extract it. To retrain the model you need Python 3.12 or newer, and to run the tests you need Node.js.

## Running the application

Open `Digits.html` in your browser. There is nothing to build or start.

If you would rather use a local address, run this in the project folder and open <http://127.0.0.1:8000/Digits.html>:

```bash
python -m http.server 8000 --bind 127.0.0.1
```

**A short tour**

1. Draw one horizontal stroke, look at the prediction, then turn it into a 7.
2. Leave a gap and write a second digit. Select either large numeral to see how it was read.
3. Point at the biggest neuron and follow its sum.
4. Press <kbd>M</kbd> to see a digit that the network gets wrong.
5. Scroll to **How it learned**, press **Replay** and select a weight to follow.

## Retraining the model

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python train.py
```

**macOS and Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train.py
```

The script prints the test score with the first and last epoch, then rebuilds `Digits.html`. A retrain on Windows with Python 3.12 and the pinned packages took about 13 seconds and produced exactly the same weights as the published model. Other versions or processors may give slightly different numbers.

If you only change the page, there is no need to retrain. Edit `viewer.html`, then run:

```bash
node build.cjs
```

## Testing

```bash
node test.cjs
```

The script stops with an error if a check fails. It covers:

- the eight known misreads and all 46 training checkpoints;
- training replay, the epoch slider and weight selection;
- the neuron inspector, including whether its sums match the network's output;
- splitting strokes into one or two digits;
- drawing history, marking, undo and clear.

It also writes the probabilities for all 360 test images to `pred.json`, which Git ignores. The tests use a stand-in for the page, so they don't check how it looks in a real browser.

## Limitations

- **Always answers with a digit.** It has no "not a number" option, so a scribble can still get a confident answer.
- **Your handwriting is harder than the test.** The 97.78% comes from a random split of one dataset, so the same writers can appear in training and testing. Expect more mistakes on mouse and touch drawings.
- **Two digits need a gap.** Digits that touch are read as one. Three or more are not supported: the closest ones are merged until two are left.
- **Small writing loses detail.** The pen has a fixed width, so the loop of a small 6 can fill in and be read as a 4.
- **The replay covers the output layer only.** Predictions always use the final model, including while you move through earlier epochs.
- **Drawings aren't saved.** Your last five disappear when you reload the page.

## Future improvements

These are ideas, not features that exist today:

- train on drawings made with a mouse or finger, to match how the app is used;
- adapt the pen width to the size of the writing;
- add a way to say "this is not a digit";
- test on writers who are completely absent from the training data;
- record every layer during training, so the whole network can be replayed;
- add automated tests in a real browser.

## License and acknowledgements

**Code.** This repository doesn't include a license file, so no open-source license has been granted for the code. Please ask before reusing it.

**Tools.** Made with coding assistance from OpenAI Codex and Claude Code.

**Data.** [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak, UCI Machine Learning Repository, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project uses the subset distributed with [scikit-learn](https://scikit-learn.org), rescales its pixel values and includes the held-out images in the app.

**Typeface.** The app includes a subset of [Mona Sans](https://github.com/github/mona-sans), renamed as its license requires, under the [SIL Open Font License 1.1](https://openfontlicense.org).

<div align="center">
<br>
<img src="assets/favicon.svg" alt="" width="56">
<br>
<sub><b>NeuroTrace</b> · See how a neural network thinks.</sub>
</div>
