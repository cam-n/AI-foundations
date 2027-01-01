# Machine Learning and Deep Learning Fundamentals

## Overview

```mermaid
flowchart LR
    R(["This README"]) --> P["AI Pipeline"]
    R --> A["A. Machine Learning"]
    R --> B["B. Deep Learning"]
    R --> C["C. Applications"]
    R --> D["D. Transformers Explained"]

    A --> A1["Supervised"] --> A1x["1. Linear Regression<br/>2. Logistic Regression<br/>3. SVM<br/>4. k-NN<br/>5. Naive Bayes<br/>6. Decision Tree<br/>7. Ensemble Learning"]
    A --> A2["Unsupervised"] --> A2x["8. k-Means<br/>9. PCA"]
    A --> A3["Reinforcement"] --> A3x["10. Q-Learning"]

    B --> B0["Neural Network Basics"] --> B0x["Neuron, activation,<br/>training loop"]
    B --> B1["Supervised"] --> B1x["1. MLP<br/>2. CNN<br/>3. RNN, LSTM, GRU"]
    B --> B2["Self-supervised"] --> B2x["4. Transformer<br/>(self-attention)"]
    B --> B3["Unsupervised"] --> B3x["5. Autoencoder<br/>6. GAN<br/>7. Diffusion Model"]
    B --> B4["Reinforcement"] --> B4x["Deep RL: DQN, PPO, SAC"]

    C --> C1["Computer Vision"] --> C1x["1. CNN<br/>2. YOLO"]
    C --> C2["NLP"] --> C2x["3. Tokenization<br/>4. Vectorization<br/>5. Embedding<br/>6. RNN and LSTM<br/>7. Self-Attention and Transformer<br/>8. BERT<br/>9. Search Algorithms<br/>10. Reranking Model"]
    C --> C3["Multimodal and Generative"] --> C3x["Text, image, video, voice"]

    D --> Dx["1. Embedding<br/>2. Scaled Dot-Product Attention<br/>3. Multi-Head Attention<br/>4. Feed-Forward, Add & Norm<br/>5. Encoder<br/>6. Decoder<br/>7. Prediction Head<br/>8. Training<br/>9. Decoder-Only Models"]

    classDef ml fill:#E6F1FB,stroke:#185FA5,color:#042C53
    classDef dl fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef app fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    classDef tf fill:#FFF4E0,stroke:#B26A00,color:#4A2C00
    classDef root fill:#EFEFEF,stroke:#5E5E5E,color:#2C2C2C
    class R,P root
    class A,A1,A2,A3,A1x,A2x,A3x ml
    class B,B0,B1,B2,B3,B4,B0x,B1x,B2x,B3x,B4x dl
    class C,C1,C2,C3,C1x,C2x,C3x app
    class D,Dx tf
    classDef list text-align:left
    class A1x,A2x,A3x,B0x,B1x,B2x,B3x,B4x,C1x,C2x,C3x,Dx list
```

## AI Pipeline

```text
Data Collection (Image/Video, Text, Voice)
  → Data Processing
  → AI (Training)
  → Output
  → Evaluation
  → Deployment (Environments)
  → AI (Inference)
  → Monitoring
```

**Evolution of AI:** Rule-based Systems (if statements) → Machine Learning (ML) → Deep Learning (DL)

**Learning paradigms** (each applies to both ML and DL):

- Supervised Learning
- Unsupervised Learning
- Reinforcement Learning

## A. Machine Learning

| # | Algorithm | Learning paradigm | Task |
|---|---|---|---|
| 1 | Linear Regression | Supervised | Regression |
| 2 | Logistic Regression | Supervised | Classification |
| 3 | SVM | Supervised | Classification |
| 4 | k-NN | Supervised | Classification, Regression |
| 5 | Naive Bayes | Supervised | Classification |
| 6 | Decision Tree | Supervised | Classification, Regression |
| 7 | Ensemble Learning | Supervised | Classification, Regression |
| 8 | k-Means | Unsupervised | Clustering |
| 9 | PCA | Unsupervised | Dimensionality reduction |
| 10 | Q-Learning | Reinforcement | Sequential decision-making |

### Supervised Learning

#### 1. Linear Regression

Predicts a continuous dependent variable from one or more independent variables by fitting a linear relationship.

- Single feature: $y = ax + b$
- Multiple features: $y = a_1x_1 + a_2x_2 + \dots + a_nx_n + b$

**Examples:** housing price prediction; predicting salary ($y$) from years of experience ($x$) by finding the best-fit line.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#257de0"}}}}%%
xychart-beta
    title "y = ax + b (a = 5.1, b = 28.6)"
    x-axis "Years of experience (x)" 0 --> 10
    y-axis "Salary (y), thousand USD/year" 0 --> 100
    line [28.6, 33.8, 38.9, 44.1, 49.2, 54.4, 59.5, 64.7, 69.8, 75.0, 80.1]
```

The same line fitted to simulated data points:

![Linear regression: salary vs. experience](images/linear_regression.png)

#### 2. Logistic Regression

Linear regression + sigmoid. Outputs a class probability rather than an unbounded continuous value.

$$y = \frac{1}{1 + e^{-(ax + b)}}$$

**Example:** classifying seniority (junior or senior) from years of experience.

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#257de0"}}}}%%
xychart-beta
    title "Sigmoid of ax + b (a = 1.5, b = -6.4)"
    x-axis "Years of experience (x)" 0 --> 10
    y-axis "P(senior)" 0 --> 1
    line [0.002, 0.003, 0.007, 0.014, 0.028, 0.057, 0.111, 0.205, 0.348, 0.525, 0.696, 0.826, 0.908, 0.953, 0.977, 0.989, 0.994, 0.997, 0.999, 0.999, 1.000]
```

The same curve with simulated data points and the decision boundary:

![Logistic regression: junior vs. senior](images/logistic_regression.png)

#### 3. Support Vector Machine (SVM)

Well suited to binary classification.

- Finds the optimal decision boundary (hyperplane) separating the classes.
- Maximizes the margin, which is defined by the points closest to the boundary (support vectors).

![SVM: maximum-margin hyperplane and support vectors](images/svm.png)

#### 4. k-Nearest Neighbors (k-NN)

Supports both classification and regression. No explicit training phase. For each new data point:

1. Find the *k* most similar data points.
2. Aggregate their labels:
   - **Classification:** majority vote
   - **Regression:** mean value

**Example:** with *k* = 5, the new point has 3 neighbors from class B and 2 from class A, so it is assigned to class B.

![k-NN: majority vote with k = 5](images/knn.png)

#### 5. Naive Bayes

A probabilistic classifier based on Bayes' theorem, which gives the probability of event $A$ given that a related event $B$ has occurred:

$$P(A \mid B) = \frac{P(B \mid A) \, P(A)}{P(B)}$$

**Example:** spam detection. If the word "Free" appears frequently in spam training emails, a new email containing "Free" is more likely to be classified as spam.

Suppose 40% of emails are spam, and "Free" appears in 60% of spam and 10% of non-spam emails:

$$P(\text{spam} \mid \text{Free}) = \frac{0.6 \times 0.4}{0.6 \times 0.4 + 0.1 \times 0.6} = 0.8$$

![Naive Bayes: probability of spam given the word Free](images/naive_bayes.png)

**Why "naive"?** With multiple features ("Free", "Interesting", ...), the model assumes they are conditionally independent given the class. In practice, they are usually correlated to some degree.

#### 6. Decision Tree

A sequence of yes/no questions. Simple and interpretable, but with limited accuracy on its own. Serves as the building block for other algorithms.

**Key components:** decision node, leaf node, subtree.

**Example 1:** animal classification

```mermaid
flowchart TD
    A{"Has a mane?"} -->|Yes| B(["Lion"])
    A -->|No| C{"Has stripes?"}
    C -->|Yes| D(["Tiger"])
    C -->|No| E(["Lioness"])
```

**Example 2:** liver disease risk classification based on age, weight, and smoking status

```mermaid
flowchart TD
    A{"Age > 50?"} -->|Yes| B{"Smoker?"}
    A -->|No| C{"Weight > 90 kg?"}
    B -->|Yes| D(["High risk"])
    B -->|No| E(["Low risk"])
    C -->|Yes| F(["High risk"])
    C -->|No| G(["Low risk"])
```

> Thresholds are illustrative only, not medical criteria.

#### 7. Ensemble Learning

Combines multiple models to produce more accurate and stable predictions than a single model, like taking a majority opinion instead of asking one person.

| Method | Training | Final prediction | Main goal | Example |
|---|---|---|---|---|
| **Bagging** | Models trained independently in parallel, each on a bootstrap sample (random sampling with replacement) | Majority vote (classification) or mean (regression) | Reduce variance | Random Forest |
| **Boosting** | Weak models trained sequentially, each correcting the errors of the previous ones | Weighted sum of all models | Reduce bias | XGBoost |
| **Stacking** | Different base models trained on the training set; meta-model trained on their validation set predictions | Meta-model output | Combine the strengths of different models | SVM + k-NN + Random Forest, with Logistic Regression as meta-model |

**Bagging:** parallel training

```mermaid
flowchart LR
    D["Training data"] --> S1["Bootstrap sample 1"] --> M1["Model 1"] --> V(["Vote / mean"])
    D --> S2["Bootstrap sample 2"] --> M2["Model 2"] --> V
    D --> S3["Bootstrap sample 3"] --> M3["Model 3"] --> V
```

**Boosting:** sequential training

```mermaid
flowchart LR
    D["Training data"] --> M1["Model 1"]
    M1 -->|errors| M2["Model 2"]
    M2 -->|errors| M3["Model 3"]
    M1 --> W(["Weighted sum"])
    M2 --> W
    M3 --> W
```

**Stacking:** base models + meta-model

```mermaid
flowchart LR
    D["Training data"] --> A["SVM"]
    D --> B["k-NN"]
    D --> C["Random Forest"]
    A -->|predictions| M["Meta-model: Logistic Regression"]
    B -->|predictions| M
    C -->|predictions| M
    M --> F(["Final prediction"])
```

### Unsupervised Learning

#### 8. k-Means Clustering

Partitions data into *k* clusters, each represented by a centroid. Points within a cluster are similar to each other and distinct from those in other clusters.

1. Choose *k* and initialize *k* centroids.
2. Assign each point to its nearest centroid.
3. Move each centroid to the mean of its assigned points.
4. Repeat steps 2 and 3 until the assignments stop changing.

![k-Means: unlabeled data grouped into 3 clusters](images/kmeans.png)

**Classification vs. clustering:**

- **Classification:** labels are known in advance (e.g., tiger, lion).
- **Clustering:** labels are unknown; data is grouped by similarity alone.

#### 9. Principal Component Analysis (PCA)

Dimensionality reduction: projects N-dimensional data into a lower-dimensional space while preserving as much variance as possible.

**Example:** reducing height and weight (2D) to a single "body size" feature (1D). The two features are strongly correlated, so one component captures most of the information.

1. Standardize the features.
2. Find the direction of maximum variance (PC1). PC2 is orthogonal to PC1.
3. Project the data onto PC1 and drop PC2.

![PCA: reducing height and weight to one component](images/pca.png)

In this example, PC1 retains 93% of the total variance.

### Reinforcement Learning

An agent learns by trial and error: it interacts with an environment and aims to maximize cumulative reward. There are no labeled answers, only rewards.

```mermaid
flowchart LR
    A["Agent"] -->|action| E["Environment"]
    E -->|new state + reward| A
```

**Key concepts:**

| Term | Meaning | Example (maze) |
|---|---|---|
| **State** ($s$) | Current situation | Position in the maze |
| **Action** ($a$) | What the agent can do | Move up, down, left, right |
| **Reward** ($r$) | Feedback from the environment | +10 for reaching the exit |
| **Policy** ($\pi$) | Strategy for choosing actions | "At this cell, go right" |

**Exploration vs. exploitation:** try new actions to discover better rewards, or use the best action known so far. A common strategy is ε-greedy: take a random action with probability ε, otherwise the best known one.

#### 10. Q-Learning

Stores the expected cumulative reward of each state-action pair in a table (Q-table) and updates it after every step:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

- $\alpha$: learning rate
- $\gamma$: discount factor (how much future rewards matter)
- $s'$: next state

**Example:** a maze with $\alpha = 0.5$, $\gamma = 0.9$, a reward of +10 at the exit, and all Q-values starting at 0.

```mermaid
flowchart LR
    A["Cell A"] -->|"right, r = 0"| B["Cell B"] -->|"right, r = +10"| C(["Exit"])
```

| Episode | Q(A, right) | Q(B, right) |
|---|---|---|
| Start | 0 | 0 |
| 1 | 0 | 0 + 0.5 × (10 + 0 − 0) = **5** |
| 2 | 0 + 0.5 × (0 + 0.9 × 5 − 0) = **2.25** | 5 + 0.5 × (10 + 0 − 5) = **7.5** |

The reward gradually propagates back from the exit, so the agent learns that moving right from cell A is also valuable.

**Limitation:** a table becomes impractical when there are too many states (e.g., raw images). See [Deep Reinforcement Learning](#deep-reinforcement-learning).

## B. Deep Learning

A subset of ML that uses multi-layer neural networks to learn features directly from raw data.

| | Machine Learning | Deep Learning |
|---|---|---|
| **Features** | Mostly hand-engineered | Learned automatically |
| **Data** | Works well on small to medium datasets | Usually needs large datasets (or a pretrained model) |
| **Hardware** | CPU is often enough | GPU/TPU usually required |
| **Interpretability** | Generally higher | Generally lower |
| **Best suited to** | Tabular data | Images, text, audio |

### Neural Network Basics

**Neuron:** computes a weighted sum of its inputs plus a bias, then applies a non-linear activation function $f$:

$$y = f(w_1x_1 + w_2x_2 + \dots + w_nx_n + b)$$

With a sigmoid activation, a single neuron is equivalent to logistic regression.

**Layers:** input layer → hidden layers → output layer. "Deep" refers to having multiple hidden layers.

**Common activation functions:**

| Function | Output range | Typical use |
|---|---|---|
| ReLU | $[0, \infty)$ | Hidden layers |
| Sigmoid | $(0, 1)$ | Binary classification output |
| Softmax | $(0, 1)$, sums to 1 | Multi-class classification output |
| Tanh | $(-1, 1)$ | Hidden states in RNNs |

**Training loop:** repeated over many batches and epochs

```mermaid
flowchart LR
    A["Forward pass"] --> B["Compute loss"] --> C["Backpropagation"] --> D["Update weights"]
    D -->|next batch| A
```

1. **Forward pass:** compute predictions.
2. **Loss:** measure the prediction error (e.g., MSE for regression, cross-entropy for classification).
3. **Backpropagation:** compute the gradient of the loss with respect to each weight.
4. **Update:** adjust the weights with an optimizer (e.g., SGD, Adam).

**Reducing overfitting:** dropout, weight decay, data augmentation, early stopping.

### Architectures

| # | Architecture | Typical paradigm | Typical data | Example applications |
|---|---|---|---|---|
| 1 | MLP | Supervised | Tabular | Classification, regression |
| 2 | CNN | Supervised | Images, video | Image classification, object detection |
| 3 | RNN / LSTM / GRU | Supervised | Sequences | Time series forecasting, speech recognition |
| 4 | Transformer | Self-supervised pretraining, then supervised fine-tuning | Text, images, audio | LLMs, machine translation |
| 5 | Autoencoder | Unsupervised | Any | Anomaly detection, denoising |
| 6 | GAN | Unsupervised | Mostly images | Image generation |
| 7 | Diffusion Model | Unsupervised | Images, video, audio | Text-to-image generation |

> Architectures are grouped by their most common use. The paradigm depends on the training data and objective, not on the architecture itself: for example, a CNN can be trained with labels (supervised), used inside an autoencoder (unsupervised), or used in DQN (reinforcement).

### Supervised Deep Learning

Trained on labeled data: each input comes with the correct output.

#### 1. Multilayer Perceptron (MLP)

The basic feedforward network: every neuron is connected to all neurons in the next layer (fully connected layers).

**Example:** housing price prediction from area, location, and number of rooms.

#### 2. Convolutional Neural Network (CNN)

Slides small learnable filters over the input to detect local patterns. Early layers capture edges and textures; deeper layers capture object parts and whole objects.

**Example:** animal image classification

```mermaid
flowchart LR
    A["Image"] --> B["Convolution + ReLU"] --> C["Pooling"] --> D["Fully connected"] --> E(["Lion / Tiger"])
```

#### 3. RNN, LSTM, and GRU

**Recurrent Neural Network (RNN):** processes a sequence one step at a time, carrying information forward in a hidden state. Struggles with long sequences due to vanishing gradients.

```mermaid
flowchart LR
    X1["Day 1"] --> H1["RNN cell"]
    X2["Day 2"] --> H2["RNN cell"]
    X3["Day 3"] --> H3["RNN cell"]
    H1 -->|hidden state| H2 -->|hidden state| H3 --> Y(["Day 4 forecast"])
```

**Long Short-Term Memory (LSTM):** adds a cell state (long-term memory) controlled by three gates, which helps it remember information over longer sequences:

- **Forget gate:** what to remove from memory
- **Input gate:** what new information to store
- **Output gate:** what to pass on as the hidden state

**Gated Recurrent Unit (GRU):** a simplified LSTM with two gates (update and reset) and no separate cell state. Fewer parameters and faster to train.

**Example:** predicting tomorrow's temperature from previous days.

### Self-Supervised Deep Learning

Trained on unlabeled data, with labels generated from the data itself (e.g., hide a word and predict it). Often considered a form of unsupervised learning. The pretrained model is then usually fine-tuned on a smaller labeled dataset.

#### 4. Transformer

Built on self-attention instead of recurrence. Processes tokens in parallel during training, so it scales better than RNNs.

For the full architecture and the math, see [Transformers Explained](#d-transformers-explained).

##### Self-Attention

Lets each token look at the other tokens in the same sequence and gather the information most relevant to it. Each token embedding is projected into three vectors using learned weights:

- **Query (Q):** what the token is looking for
- **Key (K):** what the token offers for matching
- **Value (V):** the information the token passes on

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

```mermaid
flowchart LR
    X["Token embeddings"] --> Q["Query"]
    X --> K["Key"]
    X --> V["Value"]
    Q --> S["Similarity scores"]
    K --> S
    S --> N["Scale + softmax"]
    N -->|attention weights| W["Weighted sum"]
    V --> W
    W --> O(["Context-aware output"])
```

1. **Score:** take the dot product of each query with every key.
2. **Scale:** divide by $\sqrt{d_k}$ (the key dimension) to keep gradients stable.
3. **Normalize:** apply softmax so that each token's weights sum to 1.
4. **Aggregate:** compute the weighted sum of the values.

**Example:** "The cat sat down because it was tired". Attention weights for the token "it":

| The | cat | sat | down | because | it | was | tired |
|---|---|---|---|---|---|---|---|
| 0.05 | **0.55** | 0.08 | 0.03 | 0.04 | 0.12 | 0.05 | 0.08 |

"it" attends most strongly to "cat", so its output representation carries information about the cat.

> Weights are illustrative only, not from a trained model.

**Multi-head attention:** runs several attention operations in parallel, each able to capture a different type of relationship.

**Positional encoding:** self-attention is order-agnostic on its own, so Transformers add position information to represent token order.

##### Transformer Types

Transformers are grouped by which tokens self-attention can see:

| Type | Self-attention | Training objective | Used for | Examples |
|---|---|---|---|---|
| **Encoder** | Bidirectional: each token sees all tokens | Typically masked token prediction | Understanding: classification, semantic search | BERT, embedding models (e.g., Sentence-BERT) |
| **Decoder** | Masked (causal): each token sees only itself and previous tokens | Next-token prediction | Generation: chatbots, code generation | GPT, Llama |
| **Encoder-decoder** | Bidirectional in the encoder, masked in the decoder; linked by cross-attention | Sequence-to-sequence prediction | Translation, summarization | T5, BART |

> Decoder-only models have no cross-attention layer, and can also translate and summarize. See [Decoder-Only Models](#9-decoder-only-models-gpt-llama).

**Encoder example:** predict a masked token using context from both sides

```mermaid
flowchart LR
    A["The cat [MASK] on the mat"] --> B["Encoder"] --> C(["sat"])
```

**Decoder example:** predict the next token, append it to the input, and repeat

```mermaid
flowchart LR
    A["The cat sat on the"] --> B["Decoder"] --> C(["mat"])
    C -->|append and repeat| A
```

### Unsupervised Deep Learning

Trained without human-provided labels to learn the structure or distribution of the data.

#### 5. Autoencoder

Compresses the input into a low-dimensional latent vector, then reconstructs it. Can be seen as a non-linear counterpart to PCA.

> Not a Transformer type: an autoencoder has both an encoder and a decoder, and can be built from MLP, CNN, or Transformer layers.

```mermaid
flowchart LR
    A["Input"] --> B["Encoder"] --> C(["Latent vector"]) --> D["Decoder"] --> E["Reconstruction"]
```

**Example:** anomaly detection. A model trained only on normal data tends to reconstruct anomalies poorly, resulting in a high reconstruction error.

#### 6. Generative Adversarial Network (GAN)

Two networks trained against each other: the generator creates fake samples, while the discriminator tries to tell real from fake.

```mermaid
flowchart LR
    Z["Random noise"] --> G["Generator"] --> F["Fake sample"] --> D["Discriminator"]
    R["Real sample"] --> D
    D --> O(["Real or fake?"])
```

**Example:** generating realistic faces.

#### 7. Diffusion Model

Learns to reverse a gradual noising process. Generates data by starting from random noise and denoising it step by step.

**Example:** text-to-image generation (e.g., Stable Diffusion). Such models are trained on image-caption pairs, with the caption guiding the denoising.

### Deep Reinforcement Learning

Combines RL with deep learning: a neural network replaces the Q-table or represents the policy directly, so the agent can handle large or continuous state spaces.

| | Classical RL | Deep RL |
|---|---|---|
| **Representation** | Table | Neural network |
| **State space** | Small, discrete | Large or continuous (e.g., images, sensor data) |
| **Algorithms** | Q-Learning, SARSA | DQN, PPO, SAC |
| **Example** | Small maze | Video games, robot control |

**DQN example:** playing a video game from raw pixels

```mermaid
flowchart LR
    S["Game screen (state)"] --> N["CNN"] --> Q["Q-value per action"] --> A(["Best action"])
    A -->|next screen + reward| S
```

**Main approaches:**

- **Value-based (e.g., DQN):** a network estimates Q-values, and the agent picks the action with the highest one.
- **Policy-based (e.g., REINFORCE):** a network outputs action probabilities directly.
- **Actor-critic (e.g., PPO, SAC):** the actor chooses actions while the critic evaluates them.

**Applications:** game playing (AlphaGo), robotics, and aligning LLMs with human preferences (RLHF).

## C. Applications

### Computer Vision (CV)

| Task | Output | Example | Example models |
|---|---|---|---|
| Image classification | One label per image | "This is a cat" | ResNet, EfficientNet, ViT |
| Object detection | Bounding boxes + labels | Location of every car in a photo | YOLO, Faster R-CNN, DETR |
| Segmentation | A label for each pixel | Road vs. sidewalk | U-Net, DeepLab, Mask R-CNN |

#### 1. CNN

The standard backbone for extracting visual features. See [Convolutional Neural Network](#2-convolutional-neural-network-cnn).

#### 2. YOLO (You Only Look Once)

A real-time object detector. Predicts all bounding boxes and classes in a single forward pass, instead of first proposing regions and then classifying them (two-stage detectors such as Faster R-CNN).

```mermaid
flowchart LR
    A["Image"] --> B["Backbone: extract features"] --> C["Neck: combine scales"] --> D["Head: predict boxes"] --> E["NMS"] --> F(["Boxes + classes + scores"])
```

- **Prediction:** each box has a position, a size, a class, and a confidence score.
- **IoU (Intersection over Union):** measures how much two boxes overlap, from 0 (none) to 1 (identical).
- **NMS (Non-Maximum Suppression):** keeps the highest-scoring box and removes others that overlap it heavily. Some newer versions do not need this step.

$$\text{IoU} = \frac{\text{Area of overlap}}{\text{Area of union}}$$

**Example:** detecting cars and pedestrians in traffic camera video.

### Natural Language Processing (NLP)

Models operate on numbers, so text must be converted first:

```mermaid
flowchart LR
    A["Raw text"] --> B["Tokenization"] --> C["Vectorization / Embedding"] --> D["Model: RNN, LSTM, Transformer"] --> E(["Output"])
```

#### 3. Tokenization

Splits text into smaller units (tokens) and maps each one to an integer ID.

| Level | "unhappy cats" becomes | Trade-off |
|---|---|---|
| Word | `unhappy`, `cats` | Cannot handle unseen words |
| Character | `u`, `n`, `h`, `a`, ... | Very long sequences |
| Subword | `un`, `happy`, `cat`, `s` | Good balance; used by most modern models |

**Common subword algorithms:** BPE (GPT), WordPiece (BERT), Unigram (T5).

> The subword split is illustrative; the actual result depends on the tokenizer.

#### 4. Vectorization

Converts text into numerical vectors. Traditional methods are based on word counts:

- **Bag of Words (BoW):** counts how often each word appears, ignoring word order.
- **TF-IDF:** gives more weight to words that are frequent in one document but rare across the others.

$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \log\frac{N}{\text{DF}(t)}$$

where $N$ is the number of documents and $\text{DF}(t)$ is the number of documents containing term $t$.

**Example (BoW):**

| Sentence | the | cat | dog | sat |
|---|---|---|---|---|
| "the cat sat" | 1 | 1 | 0 | 1 |
| "the dog sat" | 1 | 0 | 1 | 1 |

"the" appears in every sentence, so its TF-IDF weight is 0.

**Limitation:** vectors are sparse and do not capture meaning ("car" and "automobile" are unrelated).

#### 5. Embedding

Learned dense vectors in which texts with similar meanings are close together.

| Type | Behavior | Examples |
|---|---|---|
| Static | One fixed vector per word | Word2Vec, GloVe |
| Contextual | Vector depends on the surrounding text ("bank" of a river vs. a bank account) | BERT |
| Sentence / document | One vector for a whole text; used for semantic search | Sentence-BERT |

Similarity is commonly measured with cosine similarity:

$$\cos(A, B) = \frac{A \cdot B}{\lVert A \rVert \, \lVert B \rVert}$$

**Example:** with cat = [0.9, 0.1], kitten = [0.8, 0.2], and car = [0.1, 0.9] (illustrative vectors), cos(cat, kitten) ≈ 0.99 and cos(cat, car) ≈ 0.22.

#### 6. RNN and LSTM

Read text one token at a time, using memory to carry context forward. See [RNN, LSTM, and GRU](#3-rnn-lstm-and-gru).

**Example:** sentiment analysis of product reviews.

#### 7. Self-Attention and Transformer

Process all tokens together and model long-range relationships directly. Transformers have largely replaced RNNs in NLP. See [Self-Attention](#self-attention) and [Transformer Types](#transformer-types).

#### 8. BERT

An encoder-only Transformer that reads context from both directions.

1. **Pretraining (self-supervised):** predict masked tokens in large amounts of unlabeled text.
2. **Fine-tuning (supervised):** adapt to a specific task using a smaller labeled dataset.

**Example tasks:** text classification, named entity recognition, extractive question answering.

#### 9. Search Algorithms

Find the documents most relevant to a query.

| Method | How it works | Strength | Weakness |
|---|---|---|---|
| **Keyword (sparse):** BM25 | Matches exact terms, building on TF-IDF ideas | Names, codes, rare terms | Misses synonyms |
| **Semantic (dense):** embeddings | Compares query and document vectors | Understands meaning | May miss exact terms |
| **Hybrid** | Merges both result lists (e.g., Reciprocal Rank Fusion) | Combines both strengths | More complex |

**Vector search:**

- **Exact (k-NN):** compares the query with every vector. Accurate, but slow on large datasets.
- **Approximate (ANN):** searches only a promising subset. Much faster, with a small loss in accuracy. Common indexes: HNSW (graph-based), IVF (cluster-based).

#### 10. Reranking Model

Reorders the initial search results with a slower but more accurate model.

| | Retriever (bi-encoder) | Reranker (cross-encoder) |
|---|---|---|
| **Input** | Query and document encoded separately | Query and document encoded together |
| **Output** | One vector each, then compared | One relevance score per pair |
| **Speed** | Fast; document vectors are precomputed | Slow; runs once per pair |
| **Applied to** | The whole collection | Only the top candidates |

```mermaid
flowchart LR
    Q["Query"] --> R["Search: top 100"] --> K["Reranker: top 5"] --> L(["LLM or user"])
    D["Document index"] --> R
```

**Example:** Retrieval-Augmented Generation (RAG). The top reranked passages are given to an LLM as context for its answer.

### Multimodal and Generative Models

Models that convert between text, images, video, and voice. Two questions explain most of them:

- **Input:** how is it turned into vectors? Each data type has its own encoder: text is split into tokens, images and video into patches, and audio is often converted to a spectrogram or audio tokens. The results are then projected to the same vector size, so one Transformer can process them together.
- **Output:** how is it generated?
  - **Text:** one token at a time, with a Transformer decoder.
  - **Images and video:** usually [diffusion](#7-diffusion-model), starting from noise and denoising step by step.
  - **Voice:** either approach.

| Task | How it works | Closed models | Open-weight models |
|---|---|---|---|
| **Text-to-text** | Transformer decoder | GPT, Claude, Gemini | Llama, Qwen, DeepSeek, Kimi |
| **Image-to-text** | Vision encoder (ViT) + text decoder | GPT, Claude, Gemini | Qwen-VL, LLaVA; OCR: PaddleOCR-VL, GLM-OCR |
| **Video-to-text** | Sampled frames → vision encoder + text decoder | Gemini | Qwen-VL, Video-LLaVA |
| **Voice-to-text** | Audio encoder + text decoder, or CTC/transducer | Deepgram, ElevenLabs Scribe | Whisper, Parakeet |
| **Text-to-image** | Diffusion guided by text | GPT Image, Midjourney, Ideogram | FLUX, Stable Diffusion, Qwen-Image |
| **Image-to-image** | Image generation guided by an input image and text | Nano Banana, GPT Image | FLUX Kontext, Qwen-Image-Edit, ControlNet |
| **Text-to-video** | Diffusion over space and time | Veo, Kling, Seedance | Wan, HunyuanVideo, LTX-Video |
| **Text-to-voice** | Audio tokens, or flow matching on a spectrogram | ElevenLabs, Gemini TTS | Qwen3-TTS, Kokoro, F5-TTS |
| **Voice-to-voice** | Voice-to-text → LLM → text-to-voice, or one end-to-end model | GPT-Realtime, Gemini Live | Moshi, Kimi-Audio |

> Examples as of January 2027. Models change quickly, closed models do not always publish their architecture, and some model families have both open and closed versions. Check the license before commercial use.

## D. Transformers Explained

The math behind the original encoder-decoder Transformer (Vaswani et al., "Attention Is All You Need", 2017).

<img src="images/transformer_architecture.png" alt="Transformer architecture with its four main parts marked: embedding, encoder, decoder, prediction head" width="600">

*Source: Vaswani et al. (2017), Figure 1, with the four main parts marked.*

| Part | Role |
|---|---|
| **1. [Embedding](#1-embedding)** | Encodes each token as a vector carrying its meaning and position |
| **2. [Encoder](#5-encoder)** | Enriches each vector with information from the surrounding tokens |
| **3. [Decoder](#6-decoder)** | Combines the tokens generated so far with the encoder output |
| **4. [Prediction Head](#7-prediction-head)** | Gives a probability for every token in the vocabulary |

**Notation:**

| Symbol | Meaning | Value in the paper |
|---|---|---|
| $n$, $m$ | Number of source and target tokens | varies |
| $d$ | Size of each token vector, also written $d_{model}$ | 512 |
| $h$ | Number of attention heads | 8 |
| $d_k$ | Size of each query and key, $d / h$ | 64 |
| $d_{ff}$ | Hidden size of the feed-forward network | 2048 |
| $N$ | Number of blocks in the encoder and in the decoder | 6 |
| $v$ | Vocabulary size | about 37,000 (English-German) |

All matrices named $W$ and $E$, and the vectors $b$, are learned during training.

### 1. Embedding

Converts each token into a vector of size $d$ that carries both its meaning and its position.

#### Token Embedding

Represents the meaning of each token as a vector of size $d$. The idea is the same as in Word2Vec, GloVe, and FastText: tokens with similar meanings have similar vectors ("tiger" is close to "lion", "mathematics" is close to "statistics").

<img src="images/token_embedding.png" alt="Word embeddings: words with similar meanings have similar vectors" width="550">

Token $t$ selects one row $E_t$ of the embedding matrix $E \in \mathbb{R}^{v \times d}$, which is learned during training.

#### Positional Embedding

Represents the position of each token in the text.

**Why is it needed?** A Transformer processes all tokens in parallel, so on its own it does not know which token comes before or after another.

<img src="images/transformer_parallel.png" alt="A Transformer processes all tokens in parallel" width="400">

For position $i$ and vector component $j$ (both starting at 0):

```math
PE(i, j) = \begin{cases} \sin\left(\dfrac{i}{10000^{j/d}}\right) & \text{if } j \text{ is even} \\[2ex] \cos\left(\dfrac{i}{10000^{(j-1)/d}}\right) & \text{if } j \text{ is odd} \end{cases}
```

**Example:** the positional embedding matrix for 6 positions with $d = 5$ (rounded values). Each row is the vector of one position:

<img src="images/positional_embedding.png" alt="Positional embedding matrix: each row is a position i, each column is a vector component j" width="650">

#### Output

The two vectors are added, giving one vector of size $d$ per token:

```math
x_i = \sqrt{d} \, E_t + PE_i
```

The factor $\sqrt{d}$ is the scaling used in the paper.

<img src="images/embedding_output.png" alt="Token embedding and positional embedding are added to form the output vector" width="650">

**Example:** "cats" at position 2, with an illustrative token embedding:

| | $j = 0$ | $j = 1$ | $j = 2$ | $j = 3$ |
|---|---|---|---|---|
| Token embedding (scaled) | 0.50 | 0.10 | -0.30 | 0.80 |
| Positional embedding | 0.91 | -0.42 | 0.02 | 1.00 |
| **Sum** | **1.41** | **-0.32** | **-0.28** | **1.80** |

Stacking the vectors of all tokens gives $X \in \mathbb{R}^{n \times d}$, the input of the first block.

### 2. Scaled Dot-Product Attention

**Purpose of self-attention:** each token looks at all the other tokens in the same sequence to understand its overall structure and context.

<img src="images/self_attention.png" alt="Self-attention: input vectors are projected to keys, queries, and values; scores go through softmax and are multiplied by the values to give context vectors" width="750">

**Step 1: project** the input into queries, keys, and values:

```math
Q = XW^Q \qquad K = XW^K \qquad V = XW^V \qquad Q, K, V \in \mathbb{R}^{n \times d_k}
```

**Step 2: compute** the output:

```math
\text{Attention}(Q, K, V) = \underbrace{\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)}_{A \, \in \, \mathbb{R}^{n \times n}} V
```

Softmax is applied to each row. $A_{ij}$ is how much token $i$ attends to token $j$, and each row sums to 1:

```math
A_{ij} = \frac{e^{S_{ij}}}{\sum_{k=1}^{n} e^{S_{ik}}} \qquad \text{where } S = \frac{QK^T}{\sqrt{d_k}}
```

**Why divide by $\sqrt{d_k}$?** If the components of $q$ and $k$ are independent with mean 0 and variance 1, then $q \cdot k$ has variance $d_k$. Large scores push softmax toward 0 and 1, where gradients are tiny. Dividing by $\sqrt{d_k}$ brings the variance back to 1.

**Worked example:** 3 tokens ("I", "love", "cats") with $d_k = 2$. Numbers are illustrative.

```math
Q = K = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}
\qquad
V = \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 3 & 1 \end{bmatrix}
```

Scores, then scaled by $\sqrt{2} \approx 1.41$:

```math
QK^T = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \end{bmatrix}
\qquad
S = \begin{bmatrix} 0.71 & 0 & 0.71 \\ 0 & 0.71 & 0.71 \\ 0.71 & 0.71 & 1.41 \end{bmatrix}
```

Softmax on each row, then multiply by $V$:

```math
A = \begin{bmatrix} 0.40 & 0.20 & 0.40 \\ 0.20 & 0.40 & 0.40 \\ 0.25 & 0.25 & 0.50 \end{bmatrix}
\qquad
AV = \begin{bmatrix} 1.60 & 0.80 \\ 1.40 & 1.20 \\ 1.76 & 1.00 \end{bmatrix}
```

Row 1 is the new vector for "I": 40% of its own value, 20% of "love", and 40% of "cats".

**Cost:** $A$ has $n \times n$ entries, each needing a dot product of size $d_k$. All heads together cost $O(n^2 d)$, which is why long inputs are expensive.

### 3. Multi-Head Attention

Runs several attention heads in parallel. Each head can focus on a different relationship between tokens, such as grammar or meaning.

**Step 1: split.** Each $d \times d$ weight matrix is divided by columns among the $h$ heads. The number of rows stays $d$, and each head gets $d / h$ columns:

```math
W^Q \in \mathbb{R}^{d \times d} \;\rightarrow\; W_1^Q, \dots, W_h^Q \in \mathbb{R}^{d \times d_k} \qquad d_k = \frac{d}{h}
```

$W^K$ and $W^V$ are split in the same way. $d$ must be divisible by $h$:

| $d$ | Heads $h$ | Columns per head $d_k$ |
|---|---|---|
| 768 | 2 | 384 |
| 768 | 3 | 256 |
| 512 | 8 (paper) | 64 |

**Step 2: attend.** Each head computes attention independently:

```math
\text{head}_i = \text{Attention}(XW_i^Q, \, XW_i^K, \, XW_i^V) \in \mathbb{R}^{n \times d_k}
```

<img src="images/attention_head.png" alt="One attention head: weight matrices with d rows and d_k columns produce smaller keys, queries, and values" width="750">

**Step 3: concatenate.** The heads are joined side by side, back to $h \times d_k = d$ columns, then mixed by $W^O$:

```math
\text{MultiHead}(X) = [\text{head}_1; \dots; \text{head}_h] \, W^O \in \mathbb{R}^{n \times d} \qquad W^O \in \mathbb{R}^{d \times d}
```

<img src="images/multi_head_attention.png" alt="Multi-head attention: three heads run in parallel, are concatenated, then multiplied by W^O" width="700">

The output has the same size as the input, and the total cost is similar to one full-size head.

### 4. Feed-Forward Network and Add & Norm

**Feed-forward network:** two linear layers with ReLU in between, applied to each token separately:

```math
\text{FFN}(x) = \max(0, \, xW_1 + b_1) \, W_2 + b_2 \qquad W_1 \in \mathbb{R}^{d \times d_{ff}}, \; W_2 \in \mathbb{R}^{d_{ff} \times d}
```

**Add & Norm:** wraps every attention and feed-forward layer:

```math
\text{output} = \text{LayerNorm}(x + \text{Layer}(x))
```

- **Add (residual connection):** keeps the original information and gives gradients a direct path back.
- **Norm:** rescales each token vector using its own mean $\mu$ and variance $\sigma^2$, with learned $\gamma$ and $\beta$, and a small $\epsilon$ to avoid division by zero:

```math
\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
```

> Many newer models normalize before each layer instead: $x + \text{Layer}(\text{LayerNorm}(x))$.

### 5. Encoder

A stack of $N = 6$ blocks that turns the input vectors into context-aware vectors:

<img src="images/encoder_overview.png" alt="Encoder: embeddings pass through six encoder blocks to give the encoder output Z" width="750">

Inside one block:

<img src="images/encoder_block.png" alt="Encoder block: multi-head attention and feed-forward, each followed by a residual connection and layer normalization" width="400">

Each block applies two layers, multi-head attention and a feed-forward network. Starting from $Z_0 = X$, for $l = 1, \dots, N$:

```math
Z'_l = \text{LayerNorm}(Z_{l-1} + \text{MultiHead}(Z_{l-1}))
```

```math
Z_l = \text{LayerNorm}(Z'_l + \text{FFN}(Z'_l))
```

The blocks have the same structure but different weights. The final output $Z = Z_N \in \mathbb{R}^{n \times d}$ has one context-aware vector per source token.

### 6. Decoder

A stack of $N = 6$ blocks that generates the target sentence one token at a time, using the encoder output $Z$ in every block:

<img src="images/decoder_overview.png" alt="Encoder and decoder: the encoder output Z is sent to the cross-attention layer of every decoder block" width="750">

A decoder block is an encoder block with a mask on the self-attention and an extra cross-attention layer:

<img src="images/decoder_block.png" alt="Encoder block and decoder block side by side" width="600">

Each block applies three layers: masked self-attention, cross-attention, and a feed-forward network, each followed by Add & Norm.

**Masked self-attention:** a mask $M$ is added to the scores so that a token cannot see future tokens:

```math
A = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right) \qquad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
```

Since $e^{-\infty} = 0$, future tokens get a weight of exactly 0. Using the same scores $S$ as above:

```math
S + M = \begin{bmatrix} 0.71 & -\infty & -\infty \\ 0 & 0.71 & -\infty \\ 0.71 & 0.71 & 1.41 \end{bmatrix}
\qquad
A = \begin{bmatrix} 1 & 0 & 0 \\ 0.33 & 0.67 & 0 \\ 0.25 & 0.25 & 0.50 \end{bmatrix}
```

<img src="images/masked_attention.png" alt="Masked self-attention: the mask is added to the scores, so future tokens get a weight of 0" width="750">

**Cross-attention:** brings the context of the source sentence from the encoder into the decoder. Queries come from the decoder states $H \in \mathbb{R}^{m \times d}$, while keys and values come from the encoder output $Z$:

```math
Q = HW^Q \qquad K = ZW^K \qquad V = ZW^V
```

The attention matrix has size $m \times n$: each target token looks at every source token.

<img src="images/cross_attention.png" alt="Cross-attention: queries from the decoder, keys and values from the encoder" width="750">

**Example:** at "I", the decoder is about to generate "love", so it attends mostly to "大好き" (love). At "love", it is about to generate "cats", so it attends mostly to "猫" (cat). The weights are illustrative.

### 7. Prediction Head

A fully connected (linear) layer that takes the decoder output and gives the probability of each possible next token.

Its weight matrix $W_{pred}$ has one row per token in the vocabulary and one column per component of the token vector. Softmax turns the scores (logits) into probabilities:

```math
p = \text{softmax}(h_t W_{pred}^T) \qquad W_{pred} \in \mathbb{R}^{v \times d}
```

where $h_t$ is the decoder output vector at position $t$. The vocabulary size $v$ depends on the model and its tokenizer.

<img src="images/prediction_head.png" alt="Prediction head: the decoder output is multiplied by W_pred, and softmax gives one probability per vocabulary token at each position" width="750">

> In the paper, $W_{pred}$ shares its weights with the embedding matrix $E$, which has the same size $v \times d$.

#### Generating a Sentence

Start from a special token `<start>` (also written SoS, start of sequence). At each step, pick the next token and append it to the decoder input. Stop at `<end>` (EoS, end of sequence).

<img src="images/next_token_generation.png" alt="Generation loop: the most likely token is appended to the decoder input until the end token" width="750">

**Example:** translating the Japanese sentence "猫が大好き" into "I love cats". After "I", with a vocabulary of 4 tokens (illustrative scores):

| Token | I | love | cats | `<end>` |
|---|---|---|---|---|
| Logit | 1.0 | 3.0 | 0.5 | -1.0 |
| Probability | 0.11 | **0.81** | 0.07 | 0.01 |

The model picks the most likely token, "love" (ArgMax). The full loop:

| Step | Decoder input | Next token |
|---|---|---|
| 1 | `<start>` | I |
| 2 | `<start>` I | love |
| 3 | `<start>` I love | cats |
| 4 | `<start>` I love cats | `<end>` |

### 8. Training

The loss is the cross-entropy between the predictions and the correct tokens $y_1, \dots, y_m$:

```math
L = -\frac{1}{m} \sum_{t=1}^{m} \log p_t(y_t)
```

In the example above, the correct token "love" has probability 0.81, so its loss is $-\log 0.81 \approx 0.21$. A perfect prediction gives 0.

The full target sentence is given at once, shifted right by one position. Thanks to the mask, all positions are trained in parallel. Generation, in contrast, produces one token at a time.

### 9. Decoder-Only Models (GPT, Llama)

Most modern LLMs use only the decoder stack. With no encoder, there is no encoder output $Z$, so the **cross-attention layer is removed**:

```text
Original decoder block:   Masked Self-Attention → Cross-Attention → Feed-Forward
Decoder-only block:       Masked Self-Attention → Feed-Forward
```

**Where do $K$ and $V$ come from?**

| Layer | $Q$ | $K$, $V$ | Encoder-decoder | Decoder-only |
|---|---|---|---|---|
| Masked self-attention | Decoder | Same sequence | Yes | Yes |
| Cross-attention | Decoder | Encoder output $Z$ | Yes | **Removed** |

**How does it see the source text?** The source is placed in the prompt, in the same sequence as the output. The mask hides only future tokens, so every generated token can look back at the source:

```text
Encoder-decoder:   猫 が 大好き → Encoder → Z (K, V)
                   <start> I love → Q → cross-attention → cats

Decoder-only:      Translate to English: 猫 が 大好き → I love → masked self-attention → cats
                   (Q from the last token; K and V from the whole sequence so far)
```

The same model can therefore translate, summarize, or answer questions, depending on the prompt. It learns to follow instructions such as "summarize in 3 sentences" from its training data (instruction tuning, RLHF), not from having an encoder.

> "Decoder" can be misleading here: without cross-attention, the block is the same as an encoder block with a mask on its self-attention.

### References

1. Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/pdf/1706.03762). The original Transformer paper.
2. Cho et al., Georgia Tech. [Transformer Explainer](https://poloclub.github.io/transformer-explainer/). Interactive visualization of GPT-2, a decoder-only Transformer.
3. Analytics Vidhya, Medium. [A Deep Dive into the Self-Attention Mechanism of Transformers](https://medium.com/analytics-vidhya/a-deep-dive-into-the-self-attention-mechanism-of-transformers-fe943c77e654).
4. Shawn (2025), Medium. [Self-Attention vs Cross-Attention: From Fundamentals to Applications](https://medium.com/@xiaxiami/self-attention-vs-cross-attention-from-fundamentals-to-applications-4b065285f3f8).
5. Liu et al. (2018). [Generating Wikipedia by Summarizing Long Sequences](https://arxiv.org/pdf/1801.10198). Paper. Section 4.2.3 drops the encoder and joins input and output into one sequence (section 9 above).
6. Radford et al. (2018), OpenAI. [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). Paper. GPT-1, a 12-layer decoder-only Transformer (section 9 above).
7. Ouyang et al. (2022), OpenAI. [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/pdf/2203.02155). Paper. How models learn to follow instructions (section 9 above).
8. Jay Alammar. [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/). Blog. Visual guide to a decoder-only model (section 9 above).

### Notes: Inside Modern LLMs

Almost all LLMs (GPT, Llama, DeepSeek, Qwen, Gemma) are decoder-only Transformers. They keep the structure described above and mainly improve its speed and memory use.

**Three uses of the same attention formula:**

| Type | $Q$ from | $K$, $V$ from | Future tokens hidden? |
|---|---|---|---|
| Self-attention (encoder) | Same sequence | Same sequence | No |
| Masked self-attention (decoder) | Same sequence | Same sequence | Yes, by adding $M$ before softmax |
| Cross-attention | Decoder | Encoder | No |

**Key techniques:**

| Technique | Problem | Idea |
|---|---|---|
| **KV cache** | Each new token needs $K$ and $V$ of all previous tokens | Store them instead of recomputing. Faster, but memory grows with sequence length |
| **GQA** (Grouped-Query Attention) | The KV cache is large | Groups of query heads share one set of $K$ and $V$ |
| **MLA** (Multi-head Latent Attention) | The KV cache is large | Store one small compressed vector per token, and expand it to $K$ and $V$ when needed |
| **MoE** (Mixture of Experts) | A larger model is slower | Replace the feed-forward network with many smaller ones (experts). A router picks a few for each token |

- **KV cache works because of the mask:** earlier tokens never see later ones, so their $K$ and $V$ do not change. $Q$ is not stored, because only the new token needs to ask.
- **MoE saves computation, not memory:** DeepSeek-V3 has 671B parameters and uses 37B per token, but all 671B must be loaded.
- **Experts are not assigned topics by hand:** the router learns how to split the work, token by token.

**Other common changes since 2017:** RoPE instead of sine/cosine positions, RMSNorm instead of LayerNorm (usually before each layer), and SwiGLU instead of ReLU.

**Sources:**

- GQA: [Ainslie et al. (2023)](https://arxiv.org/pdf/2305.13245)
- MLA: [DeepSeek-V2 (2024)](https://arxiv.org/pdf/2405.04434)
- MoE: [Mixtral of Experts (2024)](https://arxiv.org/pdf/2401.04088), [DeepSeek-V3 (2024)](https://arxiv.org/pdf/2412.19437)