---
icon: lucide/library
---
  
# Chapter 1: Foundations of Neural Networks

This is the first Chapter of the course. In it, we explain the basic concepts that we will use throughout the course. This Chapter also introduces the main concepts you must know before moving on to [Chapter 2](../chapter2/main.md), where we will explain the framework and technologies behind the course.

## What do we want?

As you may already know from machine learning courses, our objective is to build a model that solves a specific task. This task may be predicting a specific variable (regression) or classifying an object (classification). In the end, we create a model to solve a task that we don't know how to solve with fixed rules written by hand. The main question is how we get to this model. This is what we will answer in this Chapter, by describing the main elements needed to build it.

## Model

The first thing to explain is what exactly a model is. A model is a set of transformations that are applied to some inputs to produce an output.

The inputs might be of different types: tabular data, like the examples you can find in traditional machine learning, or images and text, which are the types of data you will explore throughout the course.

We will explore the outputs in detail later in this Chapter. For now, just think of the output as the final number that you want to predict in a regression problem, or the class in a classification problem. The output will look very different depending on the problem we are tackling.

Moreover, a model is usually divided into layers. A layer is just a specific transformation. The usual structure is a stack of many different layers that together build a more complex transformation, as shown in the following Figure:

<figure markdown="span">
  ![Model](./images/model.svg){ .full-width }
  <figcaption>A model as a stack of layers</figcaption>
</figure>

Some of these layers have parameters and others don't. These parameters are usually random at the beginning, but once we train them, we will have a specific set of parameters that makes the model predict the correct outputs for the task we want to solve. This training process is precisely what we will explain in the following Section.


## Training

One of the first things you may hear about deep learning models is that they need to be trained. Even though training is also a concept from traditional machine learning, it is worth reviewing it before going into the details of the implementation. As mentioned in the previous Section, models have parameters. When we talk about parameters, we are just talking about numbers: the weights and biases that we use in the different transformations of the model. However, we don't know beforehand which set of parameters will define a good model. At the beginning, we just have random numbers. Hence, what we are looking for is a process to find the right parameters that will make our model perform correctly in the task we are trying to solve (e.g. regression, classification, etc). We can visualize that in the following Figure:

<figure markdown="span">
  ![Training](./images/training_simple.svg){ .full-width }
  <figcaption>Training turns an untrained model into a trained one</figcaption>
</figure>

Now that we have established that training is basically finding the optimal parameters for the model, let's dive into the different parts of the training and how we actually do the training.

### Types of 

As in Machine Learning, in Deep Learning we can find 

## Stochastic Gradient Descent (SGD)




