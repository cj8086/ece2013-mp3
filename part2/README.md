# Part 2: Text classification

You are given a dataset consisting of texts which belong to 14 different classes. We have split the dataset intoa training set and a development dataset. The training set consists of 3865 texts and their corresponding classlabels from 1-14, with instances from each of the classes and the development set consists of 483 testinstances and their corresponding labels. We have already done the preprocessing of the dataset and extractedinto a Python list structure in text_main.py. Using the training set, you will learn a Naive Bayes classifier thatwill predict the right class label given an unseen text. Use the development set to test the accuracy of your learned model. Report the accuracy, recall, and F1-Score that you get on your development set. We will havea separate (unseen) train/test set that we will use to run your code after you turn it in. No other outside non-standard python libraries can be used.

## Unigram Model

The bag of words model in NLP is a simple unigram model which considers a text to be represented as a bag ofindependent words. That is, we ignore the position the words appear in, and only pay attention to their frequencyin the text. Here each text consists of a group of words. Using Bayes theorem, you need to compute the probability of a text belonging to one of the 14 classes given the words in the text. Thus you need to estimate the posterior probabilities:

$$
P(Class = C_i | Words) = \dfrac{P(Class = C_i)}{P(Words)} \prod_{All words}P(Word | Class = C_i)
$$

It is standard practice to use the log probabilities to avoid underflow. Also, P(Words) is just a constant, so it will not affect your computation.

## Training and Development

**Training**: To train the algorithm you are going to need to build a bag of words model using the texts. After you build the model, you will need to estimate the log-likelihoods $\log P(Word|Type = C_i)$.The variable $C_i$ can only take on 14 values, 1-14. Additionally, you will need to make sure you smooth the likelihoods to prevent zero probabilities. In order to accomplish this task, use Laplace.

**Development**: After you have computed the log-likelihoods, you will have your model predict class labels of the text from the development set. In order to do this, you will do MAP estimation classification using the equation shown above.

Use only the training set to learn the individual probabilities. The following results should be put in your report:

1. Plot your confusion matrix. This is a 14x14 matrix whose entry in row r and column c is thepercentage of test text from class r that are classified as class c.

2. Accuracy, recall, and F1 scores for each of the classes on the development set.

3. Top 20 feature words of each of the classes.

4. Calculate your accuracy without including the class prior into the Naive Bayes equation i.e. Only computing the ML inference of each instance. Report the change in accuracy numbers, if any. Also state your reasoning for this observation. Is including the class prior always beneficial? Change your class prior to a uniform distribution. What is the change in result?