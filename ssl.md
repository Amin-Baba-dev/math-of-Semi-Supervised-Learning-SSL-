# Semi-Supervised Learning: A Step-by-Step Walkthrough with Real Numbers

This repository demonstrates a classic **Semi-Supervised Learning (SSL)** objective. 

We combine:
- **Supervised Loss (\( \mathcal{L}_s \))**: Cross-Entropy for labeled data.
- **Unsupervised Loss (\( \mathcal{L}_u \))**: Consistency Regularization (squared difference of two distortions) for unlabeled data.
- **Ramp-up Weight (\( \lambda(t) \))**: A time-dependent coefficient to balance the two losses.

## The Master Formula

\[
\mathcal{L} = \underbrace{\mathcal{L}_s}_{\text{Cross-Entropy on labeled}} + \lambda(t) \cdot \underbrace{\frac{1}{M} \sum_{j=1}^{M} \left\| f_\theta(x_j^{(1)}) - f_\theta(x_j^{(2)}) \right\|_2^2}_{\text{Squared difference of two distortions}}
\]

---

## The Setup (Toy Example)

To make it crystal clear, we use a tiny toy example:

- **Task**: Binary classification (Class A or Class B).
- **Model output**: A vector of **2 logits** (raw scores before softmax), e.g., `[score_A, score_B]`.
- **Batch size**: 
  - 2 **labeled** samples (`N=2`) to compute \( \mathcal{L}_s \).
  - 2 **unlabeled** samples (`M=2`) to compute \( \mathcal{L}_u \).
- **Current training step** \( t \): The ramp-up weight \( \lambda(t) = 0.5 \).

---

## Step 1: The Forward Pass

We pass our data through the neural network \( f_\theta \).

### Labeled Data (\( \mathcal{L}_s \))

| Sample | True Label (One-Hot) | Model Output Logits | Softmax Probability |
| :--- | :--- | :--- | :--- |
| \( x_1 \) | [1, 0] (Class A) | [2.0, 0.5] | [0.82, 0.18] |
| \( x_2 \) | [0, 1] (Class B) | [0.5, 2.5] | [0.12, 0.88] |

### Unlabeled Data (\( \mathcal{L}_u \))

We take the 2 unlabeled images. For **each** image, we pass it through the network **twice**—once with distortion/augmentation \( \mathcal{T}_1 \) (e.g., slight rotation) and once with \( \mathcal{T}_2 \) (e.g., color jitter).

| Unlabeled Sample | Output after Distortion 1 (\( f_\theta(x_j^{(1)}) \)) | Output after Distortion 2 (\( f_\theta(x_j^{(2)}) \)) |
| :--- | :--- | :--- |
| \( x_1 \) (Unlabeled) | [1.0, 0.0] | [0.9, 0.1] |
| \( x_2 \) (Unlabeled) | [-0.5, 0.8] | [0.6, -0.4] |

---

## Step 2: Calculate the Labeled Loss (\( \mathcal{L}_s \))

We use **Categorical Cross-Entropy**. The formula is:

\[
\mathcal{L}_s = -\frac{1}{N} \sum_{i=1}^{N} \log(\text{probability of the true class})
\]

- For \( x_1 \) (True Class A, prob = 0.82): Loss = \( -\log(0.82) = \mathbf{0.198} \)
- For \( x_2 \) (True Class B, prob = 0.88): Loss = \( -\log(0.88) = \mathbf{0.128} \)

Now we average them over the batch (\( N=2 \)):

\[
\mathcal{L}_s = \frac{0.198 + 0.128}{2} = \mathbf{0.163}
\]

---

## Step 3: Calculate the Unlabeled Loss (\( \mathcal{L}_u \))

This is the **squared difference of the two distortions**, averaged over the unlabeled batch (\( M=2 \)).

**Formula for one sample:** 

\[
\| \text{Output 1} - \text{Output 2} \|_2^2
\]

This means: subtract the vectors element-wise, square each difference, and add them up.

### Sample \( x_1 \) (Unlabeled)
- Difference: \([1.0 - 0.9, \quad 0.0 - 0.1] = [0.1, -0.1]\)
- Square each: \([0.1^2, (-0.1)^2] = [0.01, 0.01]\)
- Sum them: \( 0.01 + 0.01 = \mathbf{0.02} \)

### Sample \( x_2 \) (Unlabeled)
- Difference: \([-0.5 - 0.6, \quad 0.8 - (-0.4)] = [-1.1, 1.2]\)
- Square each: \([(-1.1)^2, (1.2)^2] = [1.21, 1.44]\)
- Sum them: \( 1.21 + 1.44 = \mathbf{2.65} \)

Now we average them:

\[
\frac{1}{M} \sum_{j=1}^{M} \| \dots \|^2 = \frac{0.02 + 2.65}{2} = \mathbf{1.335}
\]

---

## Step 4: Combine Them with the Ramp-Up Weight (\( \lambda(t) \))

The ramp-up weight \( \lambda(t) = 0.5 \) controls how hard the model tries to enforce the "smoothness" constraint.

\[
\mathcal{L} = \underbrace{\mathcal{L}_s}_{\text{0.163}} + \underbrace{\lambda(t) \cdot \mathcal{L}_u}_{\text{0.5} \times \text{1.335}}
\]

\[
\mathcal{L} = 0.163 + 0.6675 = \mathbf{0.8305}
\]

---

## Step 5: What Does This Total Loss (0.8305) Actually Do?

When the optimizer (like SGD or Adam) gets this loss, it calculates gradients to update the weights \( \theta \). Here is the intuition:

1. **The \( \mathcal{L}_s \) part (0.163)** pulls the weights to make sure the model correctly classifies Sample 1 as Class A and Sample 2 as Class B.
2. **The \( \lambda(t) \cdot \mathcal{L}_u \) part (0.6675)** pulls the weights to make the outputs of unlabeled \( x_2 \) much closer together. Notice that unlabeled \( x_2 \) had a massive squared difference (2.65). The loss is telling the model: 
   > *"Hey, these two distorted views are the same underlying cat/dog image—why did your outputs go to [-0.5, 0.8] and [0.6, -0.4]? Stop that!"*

As a result, the gradient descent will update \( \theta \) to shrink that 2.65 down to a smaller number in the next forward pass, while still trying to keep the labeled cross-entropy low.

---

## Crucial Detail About \( \lambda(t) \) (The Ramp-Up)

In practice, \( \lambda(t) \) does **not** stay at 0.5 forever. 

- At **epoch 1** (early training), \( \lambda(t) \) might be **0.0**. The model ignores unlabeled data entirely and just learns from the few labels (safe, but weak).
- At **epoch 100** (later training), \( \lambda(t) \) ramps up to **1.0**. The model now heavily enforces that two distorted views of the same unlabeled image must produce identical output vectors, effectively using the massive amount of unlabeled data to smooth out the decision boundary.

---

## Final Summary

For this single training step, the fully detailed mathematical walkthrough is:

\[
\boxed{
\mathcal{L} = 0.163 + 0.5 \times 1.335 = 0.8305
}
\]

This single number is what backpropagates through your entire neural network to update every single weight!

---

## How to Use This Code (Conceptual)

If you were to implement this in PyTorch, the core training loop would look like this:

```python
# Pseudocode for the loss calculation
criterion_ce = nn.CrossEntropyLoss()
lambda_t = 0.5  # Ramp-up function value at current epoch

# Labeled data
logits_labeled = model(labeled_images)
loss_s = criterion_ce(logits_labeled, labeled_labels)

# Unlabeled data
logits_w1 = model(unlabeled_images_aug1)
logits_w2 = model(unlabeled_images_aug2)
loss_u = torch.mean((logits_w1 - logits_w2) ** 2)

# Total loss
loss = loss_s + lambda_t * loss_u
loss.backward()
optimizer.step()
