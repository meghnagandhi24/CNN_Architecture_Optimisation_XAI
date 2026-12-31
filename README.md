# CNN Architecture Design, Optimisation & Explainable AI

**Meghana Gandhi | AI Architecture · AI Engineering**

Designed, trained and progressively refined a custom convolutional neural network (CNN) from scratch for 33-class image classification. The project investigates overfitting, architectural capacity, computational trade-offs and model interpretability through progressive architectural experimentation.

Developed as part of the **IIT Delhi — AI/ML for Industry** programme.

## Key Experimental Outcomes

| Baseline test accuracy | Optimised CNN test accuracy | Improvement |
| :---: | :---: | :---: |
| **39.33%** | **55.36%** | **+16.03 percentage points** |

A subsequent capstone experiment reported **58.06% test accuracy** after extending training to 70 epochs on a subsequent dataset. It is not a direct comparison with the original CNN trials.

| Baseline CNN — training and validation | Optimised CNN — training and validation |
| :---: | :---: |
| [![Baseline CNN accuracy curves](docs/images/cnn-trial1.png)](docs/images/cnn-trial1.png) | [![Optimised CNN accuracy curves](docs/images/cnn-trial4.png)](docs/images/cnn-trial4.png) |

Saved training curves illustrate the reduction in the training–validation gap. The reported test accuracy values above are from the final project documentation; saved notebook runs have different results.

## Engineering Journey

| Milestone | Engineering focus |
| --- | --- |
| [01 — Data Engineering & Baseline CNN](#milestone-01--data-engineering--baseline-cnn) | Image preparation and explicit model training |
| [02 — Regularisation & Generalisation](#milestone-02--regularisation--generalisation) | Overfitting mitigation and generalisation |
| [03 — Architectural Optimisation](#milestone-03--architectural-optimisation) | Depth, classification capacity and pooling |
| [04 — Model Evaluation & Explainable AI](#milestone-04--model-evaluation--explainable-ai) | Error analysis, feature maps and occlusion sensitivity |

## Milestone 01 — Data Engineering & Baseline CNN

**Challenge:** Prepare images consistently and establish a baseline for multi-class classification.

**Engineering contribution:**

- Prepared 33 image categories with 84 × 84 pixel model inputs and separate training, validation and test sets.
- Applied tensor conversion, normalisation, class indexing and data loading with batch size 64.
- Built the baseline architecture with two convolutional layers and one fully connected layer.
- Implemented the training loop explicitly, controlling the forward pass, loss, gradient computation and parameter updates.

```mermaid
flowchart LR
    A["33 image classes"] --> B["Preprocess and normalise"]
    B --> C["Batched data loading"]
    C --> D["Custom CNN"]
    D --> E["Evaluate"]
    classDef default fill:#ffffff,stroke:#085c49,color:#143d34,stroke-width:3px;
    linkStyle default stroke:#085c49,stroke-width:2.5px;
```

**Image transformation example**

[<img src="docs/images/cnn-transform.png" alt="Original and transformed lipstick image" width="440">](docs/images/cnn-transform.png)

<details>
<summary><strong>View Python implementation — Explicit training loop</strong></summary>

```python
optimizer.zero_grad()
outputs = model(images)
loss = criterion(outputs, labels)
loss.backward()
optimizer.step()
```

</details>

**Outcome:** 39.33% reported test accuracy. The saved training curves show a substantial training–validation gap, establishing overfitting as a priority.

## Milestone 02 — Regularisation & Generalisation

**Challenge:** Early overfitting persisted despite batch normalisation.

| Engineering decision | Design rationale |
| --- | --- |
| Dropout (p = 0.5) | Reduce co-adaptation of learned features |
| Adam weight decay (1e-4) | Penalise large weights during optimisation |
| Data augmentation | Introduce variation in training images |
| Early stopping | Limit continued training after validation performance stops improving |

**Outcome:** The gap narrowed, but reported test accuracy decreased to **37.09%**. Regularisation alone was insufficient to improve classification performance.

## Milestone 03 — Architectural Optimisation

**Challenge:** Improve visual feature extraction and classifier capacity while balancing training time.

### Progressive CNN architecture

```mermaid
flowchart TD
    A["Baseline: 2 Conv + 1 FC · 39.33%"] --> B["Expanded classifier: 2 Conv + 3 FC · 42.18%"]
    B --> C["Deeper CNN: 3 Conv + 3 FC · 55.36%"]
    classDef default fill:#ffffff,stroke:#085c49,color:#143d34,stroke-width:3px;
    linkStyle default stroke:#085c49,stroke-width:2.5px;
```

Simplified configurations; pooling, activation and regularisation operations are omitted for clarity.

### Experimental results

| Trial | Engineering decision | Reported test accuracy |
| :---: | --- | :---: |
| 1 | Baseline CNN | 39.33% |
| 2 | Regularisation | 37.09% |
| 3 | Expand fully connected layers from 1 to 3 | 42.18% |
| 4 | Increase convolutional depth from 2 to 3 | **55.36%** |
| 5 | Alternative pooling and padding | Similar accuracy; slower training |
| 6 | Extended training to 70 epochs on subsequent dataset | 58.06% |

Trial 4 improved on Trial 1 by **16.03 percentage points** (40.76% relative improvement). Trial 6 used a subsequent dataset and is reported separately. Numeric results are those in the final project documentation, not newly reproduced benchmark results.

Increasing convolutional depth yielded the largest reported improvement between successive numerical trials on the original dataset. Alternative pooling was discarded because it increased training time without meaningful accuracy improvement.

<details>
<summary><strong>View Python implementation — Custom forward pass</strong></summary>

```python
def forward(self, x):
    out = self.layer1(x)
    out = self.layer2(out)
    out = self.layer3(out)
    out = out.reshape(out.size(0), -1)
    out = self.dropout(nn.ReLU()(self.fc1(out)))
    out = self.dropout(nn.ReLU()(self.fc2(out)))
    out = self.fc3(out)
    return out
```

</details>

**Outcome:** Improved feature extraction and classification capacity, with a narrower observed training–validation gap in the selected optimised run.

## Milestone 04 — Model Evaluation & Explainable AI

**Challenge:** Understand model errors and the spatial regions influencing classification beyond aggregate accuracy.

### Misclassification analysis

| Saved incorrect prediction 1 | Saved incorrect prediction 2 |
| :---: | :---: |
| [![Predicted class 3, actual class 0](docs/images/cnn-misclass1.png)](docs/images/cnn-misclass1.png) | [![Predicted class 8, actual class 0](docs/images/cnn-misclass2.png)](docs/images/cnn-misclass2.png) |

### Convolutional feature maps

Forward hooks expose intermediate activations to inspect learned feature representations at different network depths.

| Convolutional layer 1 | Convolutional layer 3 |
| :---: | :---: |
| [![First convolutional layer feature maps](docs/images/cnn-features1.png)](docs/images/cnn-features1.png) | [![Third convolutional layer feature maps](docs/images/cnn-features3.png)](docs/images/cnn-features3.png) |

### Confusion matrix — 33 classes

[<img src="docs/images/cnn-confusion.png" alt="Saved evaluation confusion matrix across 33 classes" width="690">](docs/images/cnn-confusion.png)

Diagonal cells represent correct classifications; off-diagonal cells reveal class-level errors. Click the matrix to inspect the individual class counts.

### Occlusion sensitivity analysis

Randomly mask 25 × 25 image regions across 100 trials and accumulate the absolute change in the target-class logit. This shows score sensitivity to perturbations.

| Lion | Dalmatian |
| :---: | :---: |
| [![Lion original image and occlusion sensitivity map](docs/images/cnn-lion.png)](docs/images/cnn-lion.png) | [![Dalmatian original image and occlusion sensitivity map](docs/images/cnn-dalmatian.png)](docs/images/cnn-dalmatian.png) |

Brighter regions indicate greater accumulated score sensitivity. The original figures label the heatmaps as confidence arrays; these are not calibrated confidence or attention maps.

<details>
<summary><strong>View Python implementation — Occlusion sensitivity</strong></summary>

```python
occluded_image = image.clone()
occluded_image[0, :, y:y + occlusion_size, x:x + occlusion_size] = 0

sensitivity_map[y:y + occlusion_size, x:x + occlusion_size] += np.abs(
    original_prediction_for_label - occluded_prediction_for_label
)
```

</details>

The accumulated map is divided by the total number of trials in the original implementation.

**Outcome:** Class-level errors, intermediate activations and perturbation-based sensitivity provide complementary views of model behaviour and limitations.

## Technology Stack

Python · PyTorch · Torchvision · NumPy · Matplotlib · CNN · Computer Vision · Explainable AI

## Business Applicability

| Domain | Potential application |
| --- | --- |
| E-commerce and retail | Product image categorisation |
| Manufacturing | Visual defect classification |
| Digital asset management | Automated image tagging |
| Enterprise AI | Model error analysis and interpretability |

These are potential applications of the techniques, not verified commercial deployments.

## About This Repository

This is a public engineering showcase of a custom CNN development project, with selected training evidence, evaluation images, architecture diagrams and implementation excerpts. The results are experimental; no production performance is claimed. Full notebooks, trained weights, datasets and detailed implementation are not distributed.

[LinkedIn](https://linkedin.com/in/meghana-gandhi24) · [GitHub](https://github.com/meghnagandhi24)
