# NeuroTrace architecture

This document explains how NeuroTrace is put together and how a drawing becomes a prediction. It is written for anyone who wants to read or change the code. For installation and results, see the [README](../README.md).

- [The short version](#the-short-version)
- [From drawing to prediction](#from-drawing-to-prediction)
- [The training pipeline](#the-training-pipeline)
- [What the model data contains](#what-the-model-data-contains)
- [Inside the page](#inside-the-page)
- [How the parts communicate](#how-the-parts-communicate)
- [Reading a drawing](#reading-a-drawing)
- [Calculating a prediction](#calculating-a-prediction)
- [Drawing the network](#drawing-the-network)
- [The training replay](#the-training-replay)
- [Motion and performance](#motion-and-performance)
- [Accessibility](#accessibility)
- [Building and testing](#building-and-testing)
- [Where to change things](#where-to-change-things)

## The short version

NeuroTrace has two halves that meet in one file.

- **Python trains the model once.** `train.py` learns 2,778 numbers and writes them into the page.
- **JavaScript uses the model.** `Digits.html` holds the trained numbers and does every calculation in the browser.

There is no server, no network request and no library at run time. The font, logo, icon, model and test images are all inside `Digits.html`.

## From drawing to prediction

```mermaid
flowchart TB
    A["Handwritten drawing<br>pointer strokes on the paper"] --> B["8 × 8 pixel input<br>crop, center and shrink"]
    B --> C["64 input values<br>brightness from 0 to 1"]
    C --> D["32 ReLU neurons<br>2,080 learned numbers"]
    D --> E["16 ReLU neurons<br>528 learned numbers"]
    E --> F["10 output classes<br>170 learned numbers"]
    F --> G["Softmax<br>ten probabilities that add up to 100%"]
    G --> H["Prediction<br>the digit with the highest probability"]

    classDef paper fill:#fff9ec,stroke:#0a0d33,color:#0a0d33
    classDef layer fill:#3a50f5,stroke:#0a0d33,color:#ffffff
    classDef answer fill:#ffe14d,stroke:#0a0d33,color:#0a0d33
    class A,B,C paper
    class D,E,F,G layer
    class H answer
```

For a two-digit number, the steps from "8 × 8 pixel input" onward run once for each digit.

## The training pipeline

[`train.py`](../train.py) runs from top to bottom with no options.

```mermaid
flowchart TB
    A["Load 1,797 digit images<br>divide by 16"] --> B{"Split, seed 42,<br>balanced by digit"}
    B -- "360 images" --> T["Held-out test set"]
    B -- "1,437 images" --> C["Add four shifted copies<br>7,185 images"]
    C --> D["Random starting weights"]
    D --> E["45 epochs × 90 mini-batches<br>forward, backward, Adam"]
    E -- "after each epoch" --> F["Record loss, accuracy<br>and output weights"]
    F --> E
    E --> G["Round to 7 decimals"]
    G --> H["Evaluate: 352 of 360"]
    T --> H
    H --> I["Replace MODEL_DATA in viewer.html<br>and write Digits.html"]

    classDef step fill:#3a50f5,stroke:#0a0d33,color:#ffffff
    classDef data fill:#fff9ec,stroke:#0a0d33,color:#0a0d33
    classDef result fill:#ffe14d,stroke:#0a0d33,color:#0a0d33
    class A,T,C data
    class B,D,E,F,G,H step
    class I result
```

The score is calculated after rounding, so it describes the exact numbers that ship in the app.

## What the model data contains

`MODEL_DATA` in the template is replaced with one JSON object, which the page reads as `model`.

| Field | Shape | Used for |
| --- | --- | --- |
| `weights` | `W` 64 × 32, `b` 32, `V` 32 × 16, `c` 16, `U` 16 × 10, `d` 10 | Every prediction |
| `samples` | 360 images of 64 whole numbers, 0 to 16 | Samples, mistakes, demo and the test wall |
| `labels` | 360 digits | Checking those images |
| `checkpoints` | 46 copies of `U` | Weight map and weight history |
| `history` | 45 pairs of loss and accuracy | Training charts |
| `correct` | 352 | Recorded by the training script |

The page recalculates the test result itself. When it loads, it runs all 360 images through the network and lists the ones it misreads.

## Inside the page

[`viewer.html`](../viewer.html) contains the styles, the markup and one script. The script is divided by comments into these parts:

| Part of the script | Responsibility | Main functions |
| --- | --- | --- |
| The network | Inference on the trained weights | `dense`, `infer`, `sample` |
| Shared helpers | Colors, formatting, canvas sizing | `fit`, `square`, `tip` |
| Small motion helpers | Timed changes and magnifiers | `tween`, `wobble`, `magnifier` |
| Paper | Visible ink and the hidden copies the network reads | `paper`, `trail`, `segment`, `frameDigits` |
| Finding digits | Grouping strokes and making 8 × 8 input | `split`, `together`, `measure`, `capture`, `read` |
| Network geometry | Positions of neurons and connections | `layout`, `bezier`, `slice` |
| Network state and drawing | Current activations, the answer and painting | `render`, `strongest`, `verdict`, `paint`, `frame` |
| Inspecting neurons | Pointer, touch and keyboard inspection | `nearest`, `setFocus`, `inspect` |
| Samples and demo | Next sample, mistakes and the demo | `advance`, `stopDemo` |
| Your tests | The last five drawings | `log`, `recall`, `drawTests` |
| The 360 held-out digits | The test wall | `layWall`, `drawWall`, `describe` |
| Training replay | Charts, weight map and epoch control | `plot`, `moveHead`, `drawHeat`, `seek`, `replay` |
| Page motion | Entrances, section edges and navigation | runs once at load |

## How the parts communicate

Everything that can change the input ends in one function, `render(x)`. It receives 64 values, runs the network and updates every part of the stage from the same result. The picture and the answer therefore can't disagree.

```mermaid
flowchart LR
    P["Paper<br>strokes"] --> R["read()<br>split and measure"]
    S["Samples, mistakes,<br>demo, test wall"] --> Q["show(i)"]
    R --> X["render(x)<br>64 values"]
    Q --> X
    X --> I["infer(x)<br>activations per layer"]
    I --> V["Verdict<br>answer and confidence"]
    I --> B["Ten output bars"]
    I --> N["Network canvas"]
    I --> K["Neuron inspector"]
    V --> L["Drawing history"]

    classDef input fill:#fff9ec,stroke:#0a0d33,color:#0a0d33
    classDef core fill:#3a50f5,stroke:#0a0d33,color:#ffffff
    classDef output fill:#ffe14d,stroke:#0a0d33,color:#0a0d33
    class P,S input
    class R,Q,X,I core
    class V,B,N,K,L output
```

The main shared state is small:

| Name | Holds |
| --- | --- |
| `strokes` | Points of the current drawing, in paper units (480 × 320) |
| `found` | One entry per digit: its 64 values, crop, prediction and confidence |
| `chosen` | Which of the two digits the network is showing |
| `latest`, `layers` | The current input and the activations of all four layers |
| `focus`, `pinned` | The neuron being inspected |
| `epoch`, `unit`, `digit` | The position in the training replay and the selected weight |

The training replay is separate. It reads recorded values and never touches the weights used for predictions.

## Reading a drawing

**Two copies of the ink.** The visible paper shows a smoothed, high-resolution line. The network reads a hidden 480 × 320 canvas drawn from the same points with a 32-unit pen. Visual changes to the paper therefore can't change a prediction.

**Grouping strokes.** `split()` decides which strokes belong to the same digit. Two groups are joined when either condition is true:

- they overlap sideways by at least 45% of the narrower one;
- their center lines come within 14 units of each other.

Groups smaller than 24 units are ignored if a larger one exists. If more than two groups remain, the closest neighbors are joined until two are left, and the page says that it reads up to two digits.

**Making the 8 × 8 input.** `measure()` handles each group:

1. Find the bounding box of the ink.
2. Choose the scale `min(6.3 / width, 7.7 / height)`, so the digit fills most of the grid without being stretched.
3. Center the box on the grid and add up the ink that falls in each of the 64 cells.
4. Multiply by 1.32 and limit each value to 1.

The corner brackets on the paper show the box from step 1.

## Calculating a prediction

`infer(x)` returns the activations of all four layers, not only the answer, because the visualization needs them.

```text
h = max(0, x·W + b)      32 values
k = max(0, h·V + c)      16 values
z = k·U + d              10 scores
p = softmax(z)           10 probabilities
```

The prediction is the position of the largest value in `p`. For two digits, the confidence of the pair is the product of the two largest probabilities.

## Drawing the network

**Layout.** `layout()` keeps the pixels in their reading order and places the other layers on arcs around them. On screens up to 680 pixels wide, the same geometry is turned to run from top to bottom.

**Connections.** All 2,720 weights are drawn once, faintly, onto a background canvas that is reused for every frame. On top of it, the page draws the strongest signals for the current input. A signal is the weight multiplied by the activation that enters it. For ranking, it is also scaled by how active the receiving neuron is. The page shows up to 150 signals in the first gap, 90 in the second and 34 in the third.

| What you see | What it means |
| --- | --- |
| Light line | The signal adds to the next neuron |
| Dark line | The signal subtracts from it |
| Thicker line | A stronger signal, compared with others in the same gap |
| Filled circle | An active neuron. Its area shows its activation relative to the strongest in its layer |
| Hollow circle | A neuron whose output is zero or close to it |
| Yellow | The answer, a selection or a misread |

**Inspector.** Selecting a neuron recalculates its sum from the weights and the previous layer, then lists the inputs, bias, total and output. `test.cjs` checks that this arithmetic matches the network.

**Weight pictures.** The inspector and the weight map use Hinton diagrams: light squares are positive, dark squares are negative and area shows strength.

## The training replay

`seek(n)` moves the replay to epoch `n`. The figures, charts, weight map and selected weight all update from `history` and `checkpoints`. The page blends between neighboring epochs while it moves, but the numbers it displays are always recorded values.

Epoch 0 is the starting state. It has random weights but no recorded loss or accuracy, so the first two charts begin at epoch 1. The first time you reach this section, the replay plays through all 45 epochs quickly.

## Motion and performance

- **Signals.** A sample or a drawing recalled from your history sends a wave through the network one layer at a time, and the answer appears when the wave reaches the output. While you draw, the answer updates immediately instead. Afterwards, short bursts keep travelling along the strongest connections.
- **Neurons.** Hidden neurons hang on simulated springs. They sway slightly, lean away from the pointer and jump when a signal lands. Only their position on screen changes, never their value.
- **Page.** Headings and blocks enter as they come into view, squares drift behind each section, and section edges follow the scroll position in browsers that support scroll-driven animation.
- **Cost.** The network is painted only while it is on screen, and decorative motion pauses in sections that are off screen. The background connections are not redrawn for each frame.
- **Reduced motion.** When the system asks for reduced motion, the page shows final states at once and no animation loop runs.

## Accessibility

- The network, test wall and weight map can be explored with the arrow keys.
- Each completed stroke announces the prediction to screen readers.
- Buttons, canvases and charts have text labels, and misreads are marked with words and an icon as well as color.
- All animation respects the system's reduced motion setting.

## Building and testing

| Command | Reads | Writes |
| --- | --- | --- |
| `python train.py` | Digits dataset, `viewer.html` | `Digits.html`, with a newly trained model |
| `node build.cjs` | `viewer.html`, the model in `Digits.html` | `Digits.html`, with the same model |
| `node test.cjs` | `Digits.html` | `pred.json`, the 360 sets of probabilities |

`test.cjs` runs the page's script with small stand-ins for the browser's canvas and elements. This checks the calculations and the state after each action, but not the appearance.

## Where to change things

| To change | Edit | Then run |
| --- | --- | --- |
| The look or behavior of the page | `viewer.html` | `node build.cjs` and `node test.cjs` |
| The training or the data | `train.py` | `python train.py` and `node test.cjs` |
| The number or size of layers | Both files. The page's layer names, labels and layout expect 64, 32, 16 and 10 | Both of the above |

A retrained model can misread different images. `test.cjs` expects exactly eight misreads, so update that number if you change the training.
