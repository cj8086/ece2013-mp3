# Part 1: Digit image classification
## Naive Bayes model
**Features**: Each image consists of 28*28 pixels which we represent as a flattened array of size 784,  where each feature/pixel Fi takes on intensity values from 0 to 255 (8 bit grayscale).
**Training**: The goal of the training stage is to estimate the likelihoods P(Fi | class) for every pixel location i and for every digit class (0, 1, 2, 3, 4, 5, 6, 7, 8, 9). The likelihood estimate is defined as

P(Fi = f | class) = (# of times pixel i has value f in training examples from this class) / (Total # oftraining examples from this class)

In addition, as discussed in the lecture, you have to smooth the likelihoods to ensure that there are no zero counts. Laplace smoothing is a very simple method that increases the observation count of everyvalue f by some constant k. This corresponds to adding k to the numerator above, and k*V to the denominator (where V is the number of possible values the feature can take on). The higher the value of k, the stronger the smoothing. Experiment with different values of k (say, from 0.1 to 10) and find the one that gives the highest classification accuracy. You should also estimate the priors P(class) by the empirical frequencies of different classes in the training set.


**Testing**: You will perform maximum a posteriori (MAP) classification of test digit class according to the learned Naive Bayes model. Suppose a test image has feature values f1, f2, ... , f784. According to this model, the posterior probability (up to scale) of each class given the digit is given by 

P(class) ⋅ P(f1 | class) ⋅ P(f2 | class) ⋅ ... ⋅ P(f784 | class)

Note that in order to avoid underflow, it is standard to work with the log of the above quantity: 

log P(class) + log P(f1 | class) + log P(f2 | class) + ... + log P(f784 | class) 

After you compute the above decision function values for all ten classes for every test image, you willuse them for MAP classification.

**Evaluation**: Report your performance in terms of average classification rate and the classification rate for each digit (percentage of all test images of a given item correctly classified). Also report your confusion matrix. This is a 10x10 matrix whose entry in row r and column c is the percentage of test images from class r that are classified as class c. In addition, for each class, show the test examples from that class that have the highest and the lowest posterior probabilities according to your classifier. You can think of these as the most and least "prototypical" instances of each digit class (and the least "prototypical" one is probably misclassified).

**Likelihood visualization**: When using classifiers in real domains, it is important to be able to inspect what they have learned. One way to inspect a naive Bayes model is to look at the most likely features for a given label. Another tool for understanding the parameters is to visualize the feature likelihoods for high intensity pixels of each class. Here high intensities refer to pixel values from 128 to 255. Therefore, the likelihood for high intensity pixel feature Fi of class c1 is sum of probabilities of the top 128 intensities at pixel location i of class c1.

$$
\text{Feature likelihood} (F_i, c_1) = \sum_{k=128}^{255} P(F_i = k | c_1)
$$

For each of the ten classes, plot their trained likelihoods for high intensity pixel features to see what likelihood they have learned.