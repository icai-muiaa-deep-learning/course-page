---
icon: lucide/library
---
  
# Chapter 3: Multi Layer Perceptrons

This Chapter explores in detail certain concepts that we briefly mentioned in [Chapter 1](../chapter1/main.md). Specifically, here you will learn about the simplest networks in Deep Learning: Multi Layer Perceptrons. We will explore Linear and Non-Linear Layers, Initialization, Loss Functions and Basic Optimization.

From this Chapter on, we will illustrate the theoretical concepts with code snippets so you can see how they are implemented. Basically, we will put into practice what you have learned in [Chapter 2](../chapter2/main.md).

## Linear Layers

These layers are the simplest ones that we use in Deep Learning. They apply a Linear (Affine) transformation. Basically, we are using a set of weights and biases to transform the inputs into some outputs. 

### Perceptron

Now that we have explored how Linear Layers work, we are about to show their limitations. In order to that, we must introduce one of the first Deep Learning models, the Perceptron.

The revolution of Deep Learning started only a few years ago (the first Deep Learning model to win the ImageNet competition did so in 2012), but some of these algorithms were invented more than 50 years ago. Here we start by explaining them, to understand their limitations.

Specifically, the Perceptron was introduced by Frank Rosenblatt in 1957. This was a really simple model, composed by a Linear Layer followed by an Activation Function (basically, a Non-Linear Layer, which will be explained in detail later). It can be visualized in the following Figure:

<figure markdown="span">
  ![Perceptron](./images/perceptron.svg){ .width-80 }
  <figcaption>Perceptron with two inputs and a bias input</figcaption>
</figure>

This model can solve many problems but it also has come limitations as we will see in the following [Section](#and-or-and-xor).

### AND, OR and XOR

A classic way to see what a Perceptron can and cannot do is to make it compute logic gates. The inputs $x_1, x_2$ are either 0 or 1, and the activation is a step function that outputs 1 if $z \geq 0$ and 0 otherwise:

$$
y = \begin{cases} 1 & \text{if } w_1 x_1 + w_2 x_2 + w_0 \geq 0 \\ 0 & \text{otherwise} \end{cases}
$$

The points where $w_1 x_1 + w_2 x_2 + w_0 = 0$ form a straight line in the $(x_1, x_2)$ plane. This line is the decision boundary: the Perceptron outputs 1 on one side and 0 on the other. Hence, a Perceptron can only solve problems where a single straight line separates the examples with output 1 from the examples with output 0. These problems are called linearly separable.

AND and OR are linearly separable, so one Perceptron is enough. With $w_1 = w_2 = 1$:

- **AND**: $w_0 = -1.5$. Only $(1, 1)$ gives $z = 0.5 \geq 0$; the other three inputs give a negative $z$.
- **OR**: $w_0 = -0.5$. Only $(0, 0)$ gives $z = -0.5 < 0$; the other three inputs give $z \geq 0.5$.

XOR outputs 1 when exactly one of the inputs is 1. Its positive examples, $(0, 1)$ and $(1, 0)$, sit on opposite corners of the square, so no straight line can separate them from $(0, 0)$ and $(1, 1)$. We can also check it with the weights. A Perceptron that solved XOR would need:

$$
\begin{aligned}
(0, 0) \to 0 &: \quad w_0 < 0 \\
(1, 0) \to 1 &: \quad w_1 + w_0 \geq 0 \\
(0, 1) \to 1 &: \quad w_2 + w_0 \geq 0 \\
(1, 1) \to 0 &: \quad w_1 + w_2 + w_0 < 0
\end{aligned}
$$

Adding the second and third conditions gives $w_1 + w_2 + w_0 \geq -w_0$, and $-w_0 > 0$ by the first condition, so $w_1 + w_2 + w_0 > 0$. This contradicts the last condition, so no choice of weights works. Minsky and Papert pointed out this limitation in their book *Perceptrons* (1969), and it slowed down research on neural networks for years.

<figure markdown="span">
  ![AND, OR and XOR](./images/logic_gates.svg){ .full-width }
  <figcaption>A single line separates the outputs of AND and OR, but not those of XOR</figcaption>
</figure>

The solution is to add a layer. XOR is true when OR is true and AND is false, which is exactly the band between the two dashed lines in the Figure above. A hidden layer with two Perceptrons can compute both lines, $h_1$ (OR) and $h_2$ (AND), and an output Perceptron can then combine them:

$$
h_1 = \mathrm{step}(x_1 + x_2 - 0.5), \qquad
h_2 = \mathrm{step}(x_1 + x_2 - 1.5), \qquad
y = \mathrm{step}(h_1 - h_2 - 0.5)
$$

The hidden layer maps the four inputs to new points $(h_1, h_2)$: $(0, 0)$ goes to $(0, 0)$, both $(0, 1)$ and $(1, 0)$ go to $(1, 0)$, and $(1, 1)$ goes to $(1, 1)$. In this new representation the problem is linearly separable, so the output Perceptron can solve it with a single line.

<figure markdown="span">
  ![Two-layer perceptron for XOR](./images/xor_mlp.svg){ .full-width }
  <figcaption>A two-layer perceptron that computes XOR</figcaption>
</figure>

This only works because the step activation is non-linear. If we removed it, the two layers would collapse into a single Linear Layer, and we would be back to a single straight line, as the next section shows.

### Stacking Linear Layers

Hence, from the previous Section it can be extracted that the

Linear Layers can only model Linear behavior. But many of the problems that we have in the real world are non-linear. Hence, we need more complex models to capture this non-linear behavior. One might think that it would be enough to just stack many Linear Layers. The problem with this approach is that the combination of many Linear Layers is just another Linear Layer with different parameters, as illustrated in the following Equation and Figure:

$$
\begin{aligned}
h &= x\, W_1^{\top} + b_1 \\
z &= h\, W_2^{\top} + b_2
   = (x\, W_1^{\top} + b_1)\, W_2^{\top} + b_2
   = x\, \underbrace{(W_2 W_1)^{\top}}_{W^{\top}} + \underbrace{b_1 W_2^{\top} + b_2}_{b}
   = x\, W^{\top} + b
\end{aligned}
$$

where $x \in \mathbb{R}^{1 \times d}$, $W_1 \in \mathbb{R}^{k \times d}$, $W_2 \in \mathbb{R}^{m \times k}$ and therefore $W = W_2 W_1 \in \mathbb{R}^{m \times d}$. The two stacked layers compute exactly the same function as a single Linear Layer with weights $W$ and bias $b$, so the extra layer adds parameters but no expressive power.

<figure markdown="span">
  ![Stacked Linear Layers](./images/stacked_linear_layers.svg){ .full-width }
  <figcaption>Two stacked Linear Layers are equivalent to a single Linear Layer</figcaption>
</figure>

One might also think that adding an activation function at the end of the stack solves the problem. It does not. The stacked Linear Layers still collapse into one, so the whole model is

$$
y = \sigma\big((x\, W_1^{\top} + b_1)\, W_2^{\top} + b_2\big) = \sigma(x\, W^{\top} + b)
$$

which is exactly a single Perceptron. The final activations that we use (step, Sigmoid) are monotonic: a larger $z$ always gives a larger $y$. Hence, any threshold $c$ on the output corresponds to a threshold $t$ on the logit (for the Sigmoid, $t = \sigma^{-1}(c)$; for the step, $t = 0$):

$$
y \geq c \iff z \geq t \iff x\, W^{\top} + b \geq t
$$

and the right-hand side is a straight line in the input space (a hyperplane in more dimensions). The final activation changes the scale of the output, for example squashing it into $(0, 1)$, but it does not move or bend the decision boundary. Every level of $y$ is a line parallel to the others, so the model still cannot solve XOR, as the proof in the previous section holds for any choice of weights. The same happens with the Softmax: it preserves the order of the logits, so the predicted class is still the largest logit, and the boundary between two classes $i$ and $j$ is where $z_i = z_j$, which is again a linear equation in $x$.

<figure markdown="span">
  ![A final activation keeps the boundary linear](./images/final_activation.svg){ .full-width }
  <figcaption>A final activation turns the stack into a single Perceptron, whose decision boundary is still a straight line</figcaption>
</figure>

In the Figure, the shading shows the output $y = \sigma(z)$ of a model with $z = 4\,(x_1 + x_2 - 0.5)$ and the Sigmoid as final activation. The dashed lines are the levels $y = 0.1$ and $y = 0.9$, and the solid line is the boundary $y = 0.5$. All of them are parallel straight lines, and the point $(1, 1)$ lands on the wrong side. To bend the boundary, the non-linearity has to be placed between the Linear Layers, as in the XOR network of the previous section. This is the role of the Activation Functions.

## Activation Functions

Activation functions are non-linear functions that transform the output of the layers in a deep learning model. This non-linear behavior is precisely what allows the model to capture complex behavior. 

!!! note

    Note that without non-linear layers, stacking hidden layers would be useless, since it would be exactly the same as having one single linear layer. This is because a composition of several linear transformations is equivalent to a single linear transformation.

### Sigmoid

This activation function is typically used for binary classification as the last layer that is applied before the actual classification. The formula of the layer is the following:

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$


It basically transforms the inputs into a score in the interval (0, 1). It is represented in the following Figure:

<figure markdown="span">
  ![Sigmoid](./images/sigmoid.svg){ .width-80 }
  <figcaption>Sigmoid layer</figcaption>
</figure>

The output of the layer is read as a probability score, since it is basically mapping big positive inputs to 1 and big negative inputs to zero. Hence, it is interpreted as the probability score of belonging to the predicted class. 



!!! tip
    The outputs of the rest of the model, which are fed into the sigmoid, are called `logits`. This is because these are the values we would get by applying the inverse-logit function, which is the inverse of the sigmoid.

<figure markdown="span">
  ![From logits to probability-like scores](./images/logits.svg){ .full-width }
  <figcaption>From logits to probability-like scores</figcaption>
</figure>

!!! warning "Sigmoid Output are not real Probabilities"
    It is important to clarify here that the outputs of the Sigmoid are not real probabilities. They are often interpreted like probabilities because they are bounded between (0, 1) and they follow a similar pattern. But our model is not probabilistic and these are not real confidence estimates. In fact these predictions tend to saturate often with a very-low (near 0) or very-high (almost 1) score.

However, this layer is not used as an activation function of the hidden layers of the model. The main reason for this is that the sigmoid saturates when the magnitude of the logits is high. We can visualize this problem in the following Figure:

<figure markdown="span">
  ![Sigmoid gradient](./images/sigmoid_grad.svg){ .width-80 }
  <figcaption>Gradient of the sigmoid and its saturation zones</figcaption>
</figure>

As can be seen, the sigmoid saturates when the magnitude of its input is high. That means that the very positive and very negative zones have almost zero gradient. Having an almost zero gradient creates a problem called `Vanishing Gradients`. Although we will explain this problem in detail later, the basic concept is that we need a stable gradient to train our models. Hence, any layer that returns an almost zero gradient creates a problem while training the model. 

!!! question "Why is this not a problem when the Sigmoid is the final layer?"
    As it will be explained later in this Chapter, instead of computing the gradient of the last layer and applying the chain rule, we will compute the gradient directly from the loss function, and we will see how this gradient does not saturate with high magnitudes.

### Softmax

The Softmax layer is the generalization of the Sigmoid to the multi-class classification problem. 
Before digging deeper in the layer itself, let's review how are the outputs that we expect in a multi-class classification problem. 

In a multi-class classification problem the model processes a batch of $B$ examples at once, so the output of the last Linear Layer is a matrix of logits $Z \in \mathbb{R}^{B \times C}$, with one row per example and one column per class. The Softmax is applied to each row independently (over the classes, `dim=1` in PyTorch), so the scores $P = \mathrm{Softmax}(Z)$ keep the same shape $(B, C)$ and every row adds up to 1. The predicted class of each example is the index of its highest score, $\hat{y}_b = \arg\max_k P_{bc}$, which gives one class index per example, a vector of shape $(B,)$:

<figure markdown="span">
  ![Softmax Shapes](./images/softmax_shapes.svg){ .full-width }
  <figcaption>Multi-Class Classification Outputs</figcaption>
</figure>


The Equation of the layer would be the following:

$$
\mathrm{Softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}
$$

where $\mathbf{z} = (z_1, \dots, z_K)$ are the logits of the $C$ classes. The exponential makes every score positive, and dividing by the sum makes all the scores add up to 1. As with the Sigmoid, they are probability-like scores, not calibrated probabilities. This process is shown in the following Figure:

<figure markdown="span">
  ![Softmax](./images/softmax.svg){ .full-width }
  <figcaption>Softmax layer</figcaption>
</figure>



### ReLU

This is the most widely used non-linear layer. The main benefit of the ReLU is that it does not saturate with the input in the positive part. The only drawback is that it is not differentiable at zero. However, this usually does not have a significant impact since points at zero are extremely rare and we can just define this point in the autodiff software choosing a specific value (the same one as one of the sides, 0 or 1). However, this might have an impact when creating what we call [Dead ReLUs](#dead-relus).

The formula is the following:

$$
ReLU(x) = max(x, 0)
$$

And you can also visualize this function in this image:

<figure markdown="span">
  ![ReLU Layer](./images/relu.svg){ .full-width }
  <figcaption>ReLU layer</figcaption>
</figure>

Regarding the implementation, PyTorch offers two different implementations for layers without parameters:

```python
import torch
import torch.nn.functional as F

# Use ReLU as a class
layer = torch.nn.ReLU()
outputs: torch.Tensor = layer(inputs)

# Use it as a function
outputs = F.relu(inputs)
```

There is no difference between these two implementations; they yield exactly the same result. Also take into account that you can reuse the same layer throughout the model. The main reason for this is that under the hood PyTorch saves in the computational graph the operations that it has executed. That is why there is no difference between using the functional API, a class instance of `torch.nn` or reusing the same instance. In the following example you can visualize this precise situation.

??? example

    ```python
    import torch

    # Using different instances
    class MyModule(torch.nn.Module):
      def __init__(
        self, 
        input_dim: int, 
        hidden_dims: tuple[int, int], 
        output_dim: int
      ) -> None:
        # Call super class constructor
        super().__init__()

        # Define layers
        self.layers = torch.nn.Sequential([
          torch.nn.Linear(input_dim, hidden_dims[0]),
          torch.nn.ReLU(),
          torch.nn.Linear(hidden_dims[0], hidden_dims[1]),
          torch.nn.ReLU(),
          torch.nn.Linear(hidden_dims[1], output_dim)
        ])

        return None

    # Reusing the same instance
    class MyModule(torch.nn.Module):
      def __init__(
        self, 
        input_dim: int, 
        hidden_dims: tuple[int, int], 
        output_dim: int
      ) -> None:
        # Call super class constructor
        super().__init__()

        # Define ReLU layer
        relu = torch.nn.ReLU()

        # Define layers
        self.layers = torch.nn.Sequential([
          torch.nn.Linear(input_dim, hidden_dims[0]),
          relu,
          torch.nn.Linear(hidden_dims[0], hidden_dims[1]),
          relu,
          torch.nn.Linear(hidden_dims[1], output_dim)
        ])

        return None
    ```

#### Dead ReLUs

However, this layer also has a major problem that can prevent your model from learning. In the end, our objective is to be able to train the weights of our model. But if the output of a neuron is negative for all the examples in the training set, then our gradients will always be zero, making the neuron useless. First, let's take into account that the computation of each neuron in a neural network is the following:

```mermaid
graph LR
    A(X1) -->|W1| B(Weighted Sum);
    C(X2) -->|W2| B;
    D(X3) -->|W3| B;
    E(XN) -->|WN| B;
    B --> F(ReLU)
```

Hence, what we need to train are these weights, and for that we need the gradient coming from the next building block, in this case, the ReLU. But we must consider that the gradient looks like the following image:

<figure markdown="span">
  ![ReLU Grads](./images/relu_grad.svg){ .width-80 }
  <figcaption>ReLU layer Gradients</figcaption>
</figure>

As can be seen in the Figure, the gradient of the ReLU is zero if the input of the layer is negative. Therefore, if the output of a neuron (the weighted sum before the ReLU) is always negative, the gradients will always be zero and those weights will never be modified, so we cannot train that neuron anymore. This can also be visualized in the following Figure:

<figure markdown="span">
  ![Dead ReLU](./images/dead_relu.svg){ .full-width }
  <figcaption>Dead ReLU</figcaption>
</figure>

### LeakyReLU

There are different ways to try to overcome the dead ReLUs problem. Most of the approaches consist of tweaking the ReLU so the gradient in the negative part is not zero. One of the most popular ones is the LeakyReLU, which follows this formula:

$$
\mathrm{LeakyReLU}(x) =
\begin{cases}
x, & \text{if } x \ge 0 \\
\text{negative_slope} \cdot x, & \text{otherwise}
\end{cases}
$$

As can be seen, the only difference is the negative slope that now we have in the negative part, which prevents the zero gradient that causes dead ReLUs. This can also be visualized in the following image:

<figure markdown="span">
  ![LeakyReLU](./images/leaky_relu.svg){ .full-width }
  <figcaption>LeakyReLU layer</figcaption>
</figure>

And to implement this non-linearity, we have an implementation similar to that of the ReLU, using `torch.nn` or `torch.nn.functional`:

```python
import torch
import torch.nn.functional as F

# Use LeakyReLU as a class
layer = torch.nn.LeakyReLU()
outputs: torch.Tensor = layer(inputs)

# Use it as a function
outputs = F.leaky_relu(inputs)
```

### PReLU

However, the LeakyReLU is not the only layer that can prevent the dead ReLU problem. We also have the possibility of adding a parameter to the ReLU that regulates the slope of the negative part. Hence, the formula of this layer would be the following:

$$
\mathrm{PReLU}(x) =
\begin{cases}
x, & \text{if } x \ge 0 \\
a \cdot x, & \text{otherwise}
\end{cases}
$$

where $a$ is a learnable parameter of the layer. This gives more flexibility to this layer, since it can adjust the slope depending on the gradient. However, the downside is that now we have an extra parameter to train. 

<figure markdown="span">
  ![PReLU](./images/prelu.svg){ .full-width }
  <figcaption>PReLU layer</figcaption>
</figure>

The implementation is the following:

```python
import torch
import torch.nn.functional as F

# Use PReLU as a class
layer = torch.nn.PReLU()
outputs: torch.Tensor = layer(inputs)
```

!!! warning
    PReLU is not available in the functional API (`torch.nn.functional`) since it has a parameter that must be trained.

## Adding Hidden Layers

How 

Now that we have seen Non-Linear Layers (Activation Functions) we can see how to combine those with the Linear Layers we explored before, overcoming the limitations stated in [previous Sections](#limitations-of-linear-layers).

Specifically, if each Linear Layer has an Activation Layer, 


We can overcome the limitations of linear models by incorporating one or more hidden layers. The easiest way to do this is to stack many fully connected layers on top of one another. Each layer feeds into the following one, until we generate outputs. We can think of the first layers as our representation and the final layer as our linear predictor. This architecture is commonly called a multilayer perceptron, often abbreviated as MLP, as it can be visualized in this Figure:

<figure markdown="span">
  ![Hidden Layers](./images/hidden_layers.svg){ .width-80 }
  <figcaption>Hidden Layers</figcaption>
</figure>

This MLP has four inputs, three outputs, and its hidden layer contains five hidden units. Since the input layer does not involve any calculations, producing outputs with this network requires implementing the computations for both the hidden and output layers; thus, the number of layers in this MLP is two. Note that both layers are fully connected. Every input influences every neuron in the hidden layer, and each of these in turn influences every neuron in the output layer.

